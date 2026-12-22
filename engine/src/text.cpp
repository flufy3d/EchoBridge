// The gateway's stateless text and JSON transforms (phase 3 plan §3.1 text row, §4.4.3, §4.5, §4.6.1,
// §4.7.5, §4.8.1, §4.8.6-7, §4.9.1-2).  Each function ports one Python function rule for rule; the Python
// file:line is cited where a rule is ported (src/echobridge/*.py at 656de90).  Checked by
// `echobridge-gateway-tool --selftest var/gateway_selftest/cases.json`, whose cases
// scripts/gateway_text_cases.py generates by running that Python.
//
// Strings are worked on as code points (std::u32string) because every Python rule here indexes, counts
// and classifies str code points.  The Unicode tables come from the venv's Python (text_tables.inc,
// scripts/gen_text_tables.py), so the predicates are those of the interpreter the Python gateway runs on.

#include "text.h"

#include "asr_text.h"

#include <openssl/evp.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace eb {

namespace {

using U32 = std::u32string;
using U32V = std::u32string_view;

struct TextRange {
    uint32_t first, last;
};
struct TextFold {
    uint32_t cp;
    uint16_t off;
    uint8_t len;
};
struct TextIgnoreCase {
    uint32_t off, count;
};
#include "text_tables.inc"

constexpr size_t kNone = SIZE_MAX;

template <size_t N>
bool in_ranges(const TextRange (&t)[N], uint32_t c) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (t[mid].last < c) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo < N && t[lo].first <= c;
}

bool is_space(char32_t c) { return py_isspace((uint32_t) c); }
bool is_so_sk(char32_t c) { return in_ranges(kSoSk, c); }
bool is_digit(char32_t c) { return in_ranges(kDigit, c); }
bool is_combining(char32_t c) { return in_ranges(kCombining, c); }
bool is_alnum(char32_t c) { return in_ranges(kAlnum, c); }
bool is_printable(char32_t c) { return !in_ranges(kNonPrintable, c); }

// One input code point against the pattern letter `l` (a-z) of a re.IGNORECASE regex.  Python's sre
// also folds a few non-ASCII letters (U+017F matches "s", U+0130/U+0131 match "i", U+212A "k"), so
// the set comes from Python itself (gen_text_tables.py), not from ASCII tolower.
bool ci(char32_t c, char l) {
    const TextIgnoreCase & e = kIgnoreCase[l - 'a'];
    for (uint32_t i = 0; i < e.count; i++) {
        if (kIgnoreCasePool[e.off + i] == (uint32_t) c) {
            return true;
        }
    }
    return false;
}

// str.casefold of one code point (CPython folds code point by code point, with no context)
void casefold_append(char32_t c, U32 & out) {
    size_t lo = 0, hi = std::size(kFold);
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (kFold[mid].cp < (uint32_t) c) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < std::size(kFold) && kFold[lo].cp == (uint32_t) c) {
        for (uint8_t k = 0; k < kFold[lo].len; k++) {
            out.push_back((char32_t) kFoldPool[kFold[lo].off + k]);
        }
    } else {
        out.push_back(c);
    }
}

// ---- UTF-8 ---------------------------------------------------------------------------------------

U32 decode(const std::string & s) {
    // utf8_fix is bytes.decode("utf-8", "replace"): after it every sequence is well formed
    const std::string v = utf8_fix(s);
    U32 out;
    out.reserve(v.size());
    for (size_t i = 0; i < v.size();) {
        const auto b = (uint8_t) v[i];
        auto cont = [&](size_t k) { return (char32_t) ((uint8_t) v[i + k] & 0x3F); };
        if (b < 0x80) {
            out.push_back(b);
            i += 1;
        } else if (b < 0xE0) {
            out.push_back(((char32_t) (b & 0x1F) << 6) | cont(1));
            i += 2;
        } else if (b < 0xF0) {
            out.push_back(((char32_t) (b & 0x0F) << 12) | (cont(1) << 6) | cont(2));
            i += 3;
        } else {
            out.push_back(((char32_t) (b & 0x07) << 18) | (cont(1) << 12) | (cont(2) << 6) | cont(3));
            i += 4;
        }
    }
    return out;
}

void append_utf8(std::string & out, char32_t c) {
    if ((c >= 0xD800 && c <= 0xDFFF) || c > 0x10FFFF) {
        c = 0xFFFD;
    }
    if (c < 0x80) {
        out.push_back((char) c);
    } else if (c < 0x800) {
        out.push_back((char) (0xC0 | (c >> 6)));
        out.push_back((char) (0x80 | (c & 0x3F)));
    } else if (c < 0x10000) {
        out.push_back((char) (0xE0 | (c >> 12)));
        out.push_back((char) (0x80 | ((c >> 6) & 0x3F)));
        out.push_back((char) (0x80 | (c & 0x3F)));
    } else {
        out.push_back((char) (0xF0 | (c >> 18)));
        out.push_back((char) (0x80 | ((c >> 12) & 0x3F)));
        out.push_back((char) (0x80 | ((c >> 6) & 0x3F)));
        out.push_back((char) (0x80 | (c & 0x3F)));
    }
}

std::string encode(U32V s) {
    std::string out;
    out.reserve(s.size() * 3);
    for (char32_t c : s) {
        append_utf8(out, c);
    }
    return out;
}

// str.strip()
U32 strip(U32V t) {
    size_t b = 0, e = t.size();
    while (b < e && is_space(t[b])) {
        b++;
    }
    while (e > b && is_space(t[e - 1])) {
        e--;
    }
    return U32(t.substr(b, e - b));
}

bool blank(U32V t) {
    return std::all_of(t.begin(), t.end(), is_space);
}

bool starts_with(U32V s, U32V p) { return s.size() >= p.size() && s.compare(0, p.size(), p) == 0; }
bool ends_with(U32V s, U32V p) { return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0; }

// str.replace(old, ""): one left-to-right pass over non-overlapping matches
U32 remove_all(const U32 & s, U32V from) {
    U32 out;
    size_t i = 0;
    for (size_t j; (j = s.find(from.data(), i, from.size())) != U32::npos; i = j + from.size()) {
        out.append(s, i, j - i);
    }
    out.append(s, i, U32::npos);
    return out;
}

// ---- text.py constants ---------------------------------------------------------------------------

constexpr U32V kStrong = U"。！？!?；;\n";            // text.py:29
constexpr U32V kClause = U"，,、：:～~…";              // text.py:31
constexpr U32V kFunctionWords = U"的了吗呢吧呀啊和与在是有就都而但着过地得";  // text.py:34
constexpr long kMinChunk = 4;                         // text.py:36
constexpr U32V kMarkdown = U"`*_#>[]";               // text.py:9

bool is_strong(char32_t c) { return kStrong.find(c) != U32V::npos; }
bool is_clause(char32_t c) { return kClause.find(c) != U32V::npos; }
bool is_punct(char32_t c) { return is_strong(c) || is_clause(c); }

// Phase 4 (plan §2.9): the closing marks of PhraseDedup's post-hit skip set.  Opening marks are not here.
constexpr U32V kDedupClosing = U"」』）》〉】〕〗〙〛”’)]}";

// ---- Phase 4 helpers (phase4_interfaces.md §5.2) -------------------------------------------------

// asr.py _normalize_echo on one code point: its casefold, keeping the str.isalnum code points
void alnum_fold_append(char32_t c, U32 & out) {
    const size_t at = out.size();
    casefold_append(c, out);
    out.erase(std::remove_if(out.begin() + (std::ptrdiff_t) at, out.end(), [](char32_t x) { return !is_alnum(x); }),
              out.end());
}

U32 alnum_fold_u(U32V s) {
    U32 out;
    out.reserve(s.size());
    for (char32_t c : s) {
        alnum_fold_append(c, out);
    }
    return out;
}

// One unit of s at byte i under utf8_fix's rule (asr_text.cpp utf8_seq_len: CPython's maximal subpart):
// returns its byte length (>= 1) and sets cp, U+FFFD for an invalid run.  *cut (optional) is true when the
// run is a proper prefix of a well-formed sequence that only the end of s broke off, so more bytes could
// still complete it.
size_t utf8_unit(const std::string & s, size_t i, char32_t & cp, bool * cut = nullptr) {
    if (cut) {
        *cut = false;
    }
    const auto b = (uint8_t) s[i];
    if (b < 0x80) {
        cp = b;
        return 1;
    }
    size_t need = 0;
    uint8_t lo = 0x80, hi = 0xBF;
    char32_t v = 0;
    if (b >= 0xC2 && b <= 0xDF) {
        need = 1;
        v = b & 0x1F;
    } else if (b == 0xE0) {
        need = 2;
        lo = 0xA0;
        v = b & 0x0F;
    } else if ((b >= 0xE1 && b <= 0xEC) || b == 0xEE || b == 0xEF) {
        need = 2;
        v = b & 0x0F;
    } else if (b == 0xED) {
        need = 2;
        hi = 0x9F;
        v = b & 0x0F;
    } else if (b == 0xF0) {
        need = 3;
        lo = 0x90;
        v = b & 0x07;
    } else if (b >= 0xF1 && b <= 0xF3) {
        need = 3;
        v = b & 0x07;
    } else if (b == 0xF4) {
        need = 3;
        hi = 0x8F;
        v = b & 0x07;
    } else {
        cp = 0xFFFD;  // 0x80-0xC1, 0xF5-0xFF never start a sequence
        return 1;
    }
    size_t k = 0;
    for (; k < need && i + 1 + k < s.size(); k++) {
        const auto c = (uint8_t) s[i + 1 + k];
        if (c < (k == 0 ? lo : 0x80) || c > (k == 0 ? hi : 0xBF)) {
            break;
        }
        v = (v << 6) | (c & 0x3F);
    }
    if (k == need) {
        cp = v;
        return need + 1;
    }
    cp = 0xFFFD;
    if (cut) {
        *cut = i + 1 + k == s.size();
    }
    return 1 + k;  // the broken prefix is one replacement; the offending byte starts the next unit
}

// preempt_phrase S0 step 1: "<think>…</think>" spans (leftmost, shortest), then the stray tags until none is
// left (one str.replace pass would leave the tag a removal joins: "<<think>think>" -> "<think>")
U32 strip_think(U32 t) {
    static constexpr U32V kOpen = U"<think>", kClose = U"</think>";
    for (size_t from = 0;;) {
        const size_t i = t.find(kOpen.data(), from, kOpen.size());
        if (i == U32::npos) {
            break;
        }
        const size_t j = t.find(kClose.data(), i + kOpen.size(), kClose.size());
        if (j == U32::npos) {
            break;  // no span opens at or after i that also closes
        }
        t.erase(i, j + kClose.size() - i);
        from = i;
    }
    for (;;) {
        U32 u = remove_all(remove_all(t, kOpen), kClose);
        if (u == t) {
            return t;
        }
        t = std::move(u);
    }
}

// preempt_phrase S0 step 4: the trailing run of STRONG ∪ CLAUSE ∪ whitespace
U32 strip_phrase_tail(U32 t) {
    while (!t.empty() && (is_punct(t.back()) || is_space(t.back()))) {
        t.pop_back();
    }
    return t;
}

// ---- clean_for_tts (text.py:8-10, 39-54) ---------------------------------------------------------

// The end of `https?://|www\.` (re.IGNORECASE) starting at t[i], or kNone.  Only the letters are
// cased; ':' '/' '.' match themselves.  At most one alternative fits at i: with and without the `s`
// they differ at t[i+4], and ':' is never an IGNORECASE 's', so backtracking `s?` (text.py:8) can
// never find a second scheme for the same i.
size_t url_scheme_end(U32V t, size_t i) {
    const size_t n = t.size();
    auto at = [&](size_t k, char l) { return k < n && ci(t[k], l); };
    auto lit = [&](size_t k, char32_t c) { return k < n && t[k] == c; };
    if (at(i, 'h') && at(i + 1, 't') && at(i + 2, 't') && at(i + 3, 'p')) {
        const size_t k = at(i + 4, 's') ? i + 5 : i + 4;
        return lit(k, ':') && lit(k + 1, '/') && lit(k + 2, '/') ? k + 3 : kNone;
    }
    if (at(i, 'w') && at(i + 1, 'w') && at(i + 2, 'w') && lit(i + 3, '.')) {
        return i + 4;
    }
    return kNone;
}

// The end of a match of text.py:8 `https?://\S+|www\.\S+` that starts at t[i], or kNone.  \S is "not
// str.isspace" (re's \s for str patterns is str.isspace; gen_text_tables.py asserts it).
size_t url_match_end(U32V t, size_t i) {
    const size_t s = url_scheme_end(t, i);
    if (s == kNone) {
        return kNone;
    }
    size_t e = s;
    while (e < t.size() && !is_space(t[e])) {
        e++;
    }
    return e > s ? e : kNone;
}

// The end of a URL token of the TTS stream (FIX #4, review TEXT-R1) that starts at t[i], or kNone:
// the scheme above, then ASCII code points up to whitespace, possibly none.  Python's \S+ runs to the
// next whitespace, and a Chinese reply has none, so it swallowed every sentence glued after a URL;
// ending the token at the first non-ASCII code point keeps those sentences.  A URL with non-ASCII in
// its path (an IRI) then has that part spoken, which costs far less.  A bare scheme counts as a
// token, so "https://是官网" drops "https://" instead of letting the ':' cut read out "https:".
size_t stream_url_end(U32V t, size_t i) {
    size_t e = url_scheme_end(t, i);
    if (e == kNone) {
        return kNone;
    }
    while (e < t.size() && t[e] < 0x80 && !is_space(t[e])) {
        e++;
    }
    return e;
}

U32 clean_u(U32V t) {
    // text.py:40 _URL_RE.sub("", text): scan left to right, resume after each match
    U32 a;
    a.reserve(t.size());
    for (size_t i = 0; i < t.size();) {
        const size_t e = url_match_end(t, i);
        if (e != kNone) {
            i = e;
            continue;
        }
        a.push_back(t[i++]);
    }
    // text.py:41 the markdown runs, then text.py:44-52 categories So/Sk and U+FE0F/U+200D: both are
    // per-code-point deletions, so one pass does both
    U32 b;
    b.reserve(a.size());
    for (char32_t c : a) {
        if (kMarkdown.find(c) != U32V::npos || is_so_sk(c) || c == 0xFE0F || c == 0x200D) {
            continue;
        }
        b.push_back(c);
    }
    // text.py:53-54 \s+ -> " ", then strip: drop leading runs, fold inner runs, drop the trailing run
    U32 out;
    out.reserve(b.size());
    bool pending_space = false;
    for (char32_t c : b) {
        if (is_space(c)) {
            pending_space = true;
            continue;
        }
        if (pending_space && !out.empty()) {
            out.push_back(U' ');
        }
        pending_space = false;
        out.push_back(c);
    }
    return out;
}

// text.py:274-277
bool speakable(U32V t) {
    return std::any_of(t.begin(), t.end(), [](char32_t c) { return !is_space(c) && !is_punct(c); });
}

// ---- pop_tts_chunk (text.py:86-271) --------------------------------------------------------------

// text.py:86-87
bool ascii_word(char32_t c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '-' ||
           c == '\'';
}

// text.py:90-98: comma/colon/tilde between digits (1,000 / 3:14 / 3~5) is not a clause boundary
bool numeric_punct(U32V t, size_t i) {
    if (i == 0 || i + 1 >= t.size()) {
        return false;
    }
    return is_digit(t[i - 1]) && is_digit(t[i + 1]) && U32V(U",:：～~").find(t[i]) != U32V::npos;
}

// text.py:101-129
bool safe_cut(U32V t, size_t i) {
    if (i == 0) {
        return false;
    }
    if (i >= t.size()) {
        // the current end of the stream: an ASCII word may still be growing ("Open" before "AI")
        return !ascii_word(t.back());
    }
    const char32_t left = t[i - 1], right = t[i];
    if (ascii_word(left) && ascii_word(right)) {
        return false;
    }
    const U32V dec = U".,．";
    if (is_digit(left) && dec.find(right) != U32V::npos && i + 1 < t.size() && is_digit(t[i + 1])) {
        return false;
    }
    if (dec.find(left) != U32V::npos && i >= 2 && is_digit(t[i - 2]) && is_digit(right)) {
        return false;
    }
    if (is_combining(right)) {
        return false;
    }
    return true;
}

// text.py:132-137
long effective_count(U32V t) {
    long n = 0;
    for (char32_t c : t) {
        if (!is_space(c) && !is_punct(c)) {
            n++;
        }
    }
    return n;
}

// text.py:140-144
U32 strip_leading_noise(U32V t) {
    size_t i = 0;
    while (i < t.size() && is_space(t[i])) {
        i++;
    }
    while (i < t.size() && is_punct(t[i])) {
        i++;
        while (i < t.size() && is_space(t[i])) {
            i++;
        }
    }
    return U32(t.substr(i));
}

// text.py:147-159
size_t find_punct_index(U32V t, bool strong, long min_effective) {
    long effective = 0;
    for (size_t i = 0; i < t.size(); i++) {
        const char32_t c = t[i];
        if (strong ? is_strong(c) : is_clause(c)) {
            if (numeric_punct(t, i)) {
                continue;
            }
            if (effective >= min_effective) {
                return i;
            }
        } else if (!is_space(c) && !is_punct(c)) {
            effective++;
        }
    }
    return kNone;
}

// text.py:162-167
size_t consume_punct_run(U32V t, size_t i) {
    i++;
    while (i < t.size() && is_punct(t[i])) {
        i++;
    }
    return i;
}

// text.py:170-203.  A negative cap (never used: ChunkParams are positive) is clamped to 0 where
// Python would index from the end.
size_t find_safe_hard_cut(U32V t, long cap) {
    const long n = (long) t.size();
    const long limit = std::min(n, cap);
    for (long i = limit - 1; i >= kMinChunk; i--) {
        if (kFunctionWords.find(t[i]) != U32V::npos) {
            const long cut = i + 1;
            if (cut >= kMinChunk && safe_cut(t, cut)) {
                return cut;
            }
        }
    }
    for (long i = limit - 1; i >= kMinChunk; i--) {
        if (is_space(t[i])) {
            const long cut = i + 1;
            if (cut >= kMinChunk) {
                return cut;
            }
        }
    }
    for (long i = limit; i >= kMinChunk; i--) {
        if (safe_cut(t, i)) {
            return i;
        }
    }
    for (long i = std::max(cap, 0L); i < n; i++) {
        if (is_space(t[i]) || is_punct(t[i])) {
            if (safe_cut(t, i + 1)) {
                return i + 1;
            }
        }
    }
    return kNone;
}

struct PopU {
    U32 chunk, rest;
};

// text.py:206-271
PopU pop_u(U32V in, bool first_chunk, const ChunkParams & p) {
    const U32 buffer = strip_leading_noise(in);
    if (buffer.empty()) {
        return PopU{};
    }
    auto cut_at = [&](size_t end) { return PopU{strip(U32V(buffer).substr(0, end)), buffer.substr(end)}; };

    if (first_chunk) {
        const size_t strong = find_punct_index(buffer, true, kMinChunk);
        const size_t clause = find_punct_index(buffer, false, kMinChunk);
        if (strong != kNone || clause != kNone) {
            return cut_at(consume_punct_run(buffer, std::min(strong, clause)));
        }
        const long effective = effective_count(buffer);
        if (effective >= p.first_soft_max) {
            const size_t cut = find_safe_hard_cut(buffer, p.first_soft_max);
            if (cut != kNone) {
                return cut_at(cut);
            }
        }
        if (effective >= p.first_hard_max) {
            const size_t cut = find_safe_hard_cut(buffer, p.first_hard_max);
            if (cut != kNone) {
                return cut_at(cut);
            }
        }
        return PopU{U32(), buffer};
    }

    const size_t strong = find_punct_index(buffer, true, 1);
    if (strong != kNone) {
        return cut_at(consume_punct_run(buffer, strong));
    }
    if (effective_count(buffer) >= p.next_clause_min) {
        size_t last = kNone;
        for (size_t i = 0; i < buffer.size(); i++) {
            if (is_clause(buffer[i]) && !numeric_punct(buffer, i)) {
                last = i;
            }
        }
        if (last != kNone && (long) last + 1 >= kMinChunk) {
            return cut_at(consume_punct_run(buffer, last));
        }
    }
    if (effective_count(buffer) >= p.next_hard_max) {
        const size_t cut = find_safe_hard_cut(buffer, p.next_hard_max);
        if (cut != kNone) {
            return cut_at(cut);
        }
    }
    return PopU{U32(), buffer};
}

// FIX #4 (§4.9.2): the start of a suffix that may still grow into a URL token, so no cut may land
// inside it or right after it: the longest suffix that is a proper prefix of `https://`, `http://` or
// `www.` (re.IGNORECASE letters) and holds a code point that is not an ASCII word character.  Py bug
// #4 (docs/PHASE9.md:245): the clause cut at the ':' of "https:" sent "看 https:" to TTS and left
// "//example.com/a" to be read out.  A suffix of ASCII word characters only ("http", "www") needs no
// guard and must not get one: text.py never cuts between two of them or right after one at the
// buffer end (text.py:105-112), and a guard would change what text.py counts on URL-free text.
// "httpſ" is not such a suffix (review TEXT-R2): U+017F is an IGNORECASE 's' but not ASCII, so
// safe_cut allows a cut between 'p' and 'ſ' and after 'ſ', and "//x.cn" would be spoken.
size_t url_prefix_start(U32V t) {
    static constexpr U32V kSchemes[] = {U"https://", U"http://", U"www."};
    const size_t n = t.size();
    for (size_t len = std::min<size_t>(n, 7); len > 0; len--) {
        const U32V s = t.substr(n - len);
        if (std::all_of(s.begin(), s.end(), ascii_word)) {
            continue;
        }
        for (U32V p : kSchemes) {
            bool match = len < p.size();
            for (size_t k = 0; match && k < len; k++) {
                match = p[k] >= 'a' && p[k] <= 'z' ? ci(s[k], (char) p[k]) : s[k] == p[k];
            }
            if (match) {
                return n - len;
            }
        }
    }
    return kNone;
}

// FIX #4 (§4.9.2): `t` without its complete URL tokens (stream_url_end).  A token that stops before
// the end stopped at whitespace or at a non-ASCII code point, so it cannot grow.  `open_at` gets the
// start, in the result, of a token that reaches the end and may still grow, or kNone.  Removing a
// token can join an "http" before it with a "ſ://" after it into a new URL, so the scan repeats
// until it removes nothing.
U32 strip_stream_urls(U32V t, size_t & open_at) {
    U32 cur(t);
    for (;;) {
        U32 head;
        head.reserve(cur.size());
        bool removed = false;
        open_at = kNone;
        for (size_t i = 0; i < cur.size();) {
            const size_t e = stream_url_end(cur, i);
            if (e == kNone) {
                head.push_back(cur[i++]);
            } else if (e == cur.size()) {
                open_at = head.size();
                head.append(cur, i, U32::npos);
                break;
            } else {
                removed = true;
                i = e;
            }
        }
        if (!removed) {
            return head;
        }
        cur = std::move(head);
    }
}

// ---- is_stop_command (text.py:11-26, 57-83) ------------------------------------------------------

// the trailing class of _STOP_RE and of the tail strip (text.py:24, 68)
bool stop_trail(char32_t c) { return is_space(c) || U32V(U"。！？!?，,、；;：:吧啊呀~～").find(c) != U32V::npos; }
// the leading fillers (text.py:65)
bool stop_filler(char32_t c) { return is_space(c) || U32V(U"下一好嗯呃啊呀那个，,、").find(c) != U32V::npos; }

bool all_trail(U32V s, size_t from) {
    for (size_t i = from; i < s.size(); i++) {
        if (!stop_trail(s[i])) {
            return false;
        }
    }
    return true;
}

// a re.IGNORECASE ASCII word at s[i]: its end, or kNone
size_t ci_word(U32V s, size_t i, const char * w) {
    for (; *w; w++, i++) {
        if (i >= s.size() || !ci(s[i], *w)) {
            return kNone;
        }
    }
    return i;
}

// _STOP_RE.match(s) (text.py:11-26).  The pattern is anchored at both ends and its trailing class
// holds none of the alternatives' characters, so it matches iff one alternative is a prefix of s and
// the rest is trailing class only; every alternative is tried, as the backtracking matcher does.
// `$` also matches before a final "\n", which the trailing class (\s) covers anyway.
bool stop_regex_match(U32V s) {
    static constexpr U32V kAlternatives[] = {
        U"停", U"停一下", U"停下", U"停一停", U"停停", U"停下来", U"别说了", U"别讲了", U"不要说了", U"不要讲了",
        U"不用说了", U"不用讲了", U"不用了", U"算了", U"等等", U"等一下", U"打断一下", U"不听了",
    };
    for (U32V a : kAlternatives) {
        if (starts_with(s, a) && all_trail(s, a.size())) {
            return true;
        }
    }
    for (const char * w : {"stop", "wait"}) {
        const size_t e = ci_word(s, 0, w);
        if (e != kNone && all_trail(s, e)) {
            return true;
        }
    }
    // hold\s*on, shut\s*up: the second word starts with a letter, so \s* needs no backtracking
    const char * const pairs[][2] = {{"hold", "on"}, {"shut", "up"}};
    for (const auto & pr : pairs) {
        size_t e = ci_word(s, 0, pr[0]);
        if (e == kNone) {
            continue;
        }
        while (e < s.size() && is_space(s[e])) {
            e++;
        }
        e = ci_word(s, e, pr[1]);
        if (e != kNone && all_trail(s, e)) {
            return true;
        }
    }
    return false;
}

// ---- Python str() / repr() / json.dumps of json.loads values ------------------------------------

// float.__repr__: the shortest round-trip digits, fixed notation for -4 < decpt <= 16, else
// d[.ddd]e±XX (Python/pystrtod.c format_float_short, mode 'r', Py_DTSF_ADD_DOT_0)
std::string py_float_repr(double d) {
    if (std::isnan(d)) {
        return "nan";
    }
    if (std::isinf(d)) {
        return d < 0 ? "-inf" : "inf";
    }
    if (d == 0) {
        return std::signbit(d) ? "-0.0" : "0.0";
    }
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof buf, d, std::chars_format::scientific);  // shortest
    const std::string s(buf, r.ptr);
    std::string out;
    size_t i = 0;
    if (s[0] == '-') {
        out.push_back('-');
        i = 1;
    }
    const size_t epos = s.find('e');
    std::string digits;
    for (size_t k = i; k < epos; k++) {
        if (s[k] != '.') {
            digits.push_back(s[k]);
        }
    }
    const int exp10 = std::atoi(s.c_str() + epos + 1);
    const int decpt = exp10 + 1;
    const int nd = (int) digits.size();
    if (decpt <= -4 || decpt > 16) {
        out.push_back(digits[0]);
        if (nd > 1) {
            out.push_back('.');
            out.append(digits, 1, std::string::npos);
        }
        char e[16];
        snprintf(e, sizeof e, "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
        out += e;
    } else if (decpt <= 0) {
        out += "0.";
        out.append((size_t) -decpt, '0');
        out += digits;
    } else if (decpt >= nd) {
        out += digits;
        out.append((size_t) (decpt - nd), '0');
        out += ".0";
    } else {
        out.append(digits, 0, (size_t) decpt);
        out.push_back('.');
        out.append(digits, (size_t) decpt, std::string::npos);
    }
    return out;
}

// repr(str) (Objects/unicodeobject.c unicode_repr): single quotes unless the text holds ' and no ";
// \\ \t \n \r and the quote escaped; other ASCII controls and DEL as \xhh; non-printable non-ASCII
// as \xhh / \uhhhh / \Uhhhhhhhh; everything else verbatim
std::string py_repr_str(const std::string & s) {
    const U32 u = decode(s);
    const bool sq = u.find(U'\'') != U32::npos, dq = u.find(U'"') != U32::npos;
    const char32_t quote = sq && !dq ? U'"' : U'\'';
    std::string out;
    out.push_back((char) quote);
    char esc[16];
    for (char32_t c : u) {
        if (c == quote || c == U'\\') {
            out.push_back('\\');
            out.push_back((char) c);
        } else if (c == U'\t') {
            out += "\\t";
        } else if (c == U'\n') {
            out += "\\n";
        } else if (c == U'\r') {
            out += "\\r";
        } else if (c < 0x20 || c == 0x7F) {
            snprintf(esc, sizeof esc, "\\x%02x", (unsigned) c);
            out += esc;
        } else if (c < 0x7F) {
            out.push_back((char) c);
        } else if (!is_printable(c)) {
            if (c <= 0xFF) {
                snprintf(esc, sizeof esc, "\\x%02x", (unsigned) c);
            } else if (c <= 0xFFFF) {
                snprintf(esc, sizeof esc, "\\u%04x", (unsigned) c);
            } else {
                snprintf(esc, sizeof esc, "\\U%08x", (unsigned) c);
            }
            out += esc;
        } else {
            append_utf8(out, c);
        }
    }
    out.push_back((char) quote);
    return out;
}

std::string py_str_impl(const Json & v, bool repr) {
    switch (v.type()) {
    case Json::value_t::string:
        return repr ? py_repr_str(v.get_ref<const std::string &>()) : v.get<std::string>();
    case Json::value_t::boolean:
        return v.get<bool>() ? "True" : "False";
    case Json::value_t::null:
        return "None";
    case Json::value_t::number_integer:
        return std::to_string(v.get<int64_t>());
    case Json::value_t::number_unsigned:
        return std::to_string(v.get<uint64_t>());
    case Json::value_t::number_float:
        return py_float_repr(v.get<double>());
    case Json::value_t::array: {
        std::string out = "[";
        bool first = true;
        for (const auto & x : v) {
            if (!first) {
                out += ", ";
            }
            first = false;
            out += py_str_impl(x, true);
        }
        return out + "]";
    }
    case Json::value_t::object: {
        std::string out = "{";
        bool first = true;
        for (const auto & [k, x] : v.items()) {
            if (!first) {
                out += ", ";
            }
            first = false;
            out += py_repr_str(k);
            out += ": ";
            out += py_str_impl(x, true);
        }
        return out + "}";
    }
    default:
        return std::string();
    }
}

// json.dumps string encoding with ensure_ascii=False (Lib/json/encoder.py py_encode_basestring)
void py_json_str(const std::string & s, std::string & out) {
    out.push_back('"');
    char esc[8];
    for (char ch : s) {
        const auto c = (unsigned char) ch;
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        default:
            if (c < 0x20) {
                snprintf(esc, sizeof esc, "\\u%04x", c);
                out += esc;
            } else {
                out.push_back(ch);
            }
        }
    }
    out.push_back('"');
}

// json.dumps(v, ensure_ascii=False, separators=(",", ":")) (Lib/json/encoder.py: floats by
// float.__repr__, NaN/Infinity spelled as Python does)
void py_json(const Json & v, std::string & out) {
    switch (v.type()) {
    case Json::value_t::null: out += "null"; break;
    case Json::value_t::boolean: out += v.get<bool>() ? "true" : "false"; break;
    case Json::value_t::number_integer: out += std::to_string(v.get<int64_t>()); break;
    case Json::value_t::number_unsigned: out += std::to_string(v.get<uint64_t>()); break;
    case Json::value_t::number_float: {
        const double d = v.get<double>();
        if (std::isnan(d)) {
            out += "NaN";
        } else if (std::isinf(d)) {
            out += d < 0 ? "-Infinity" : "Infinity";
        } else {
            out += py_float_repr(d);
        }
        break;
    }
    case Json::value_t::string: py_json_str(v.get_ref<const std::string &>(), out); break;
    case Json::value_t::array: {
        out.push_back('[');
        bool first = true;
        for (const auto & x : v) {
            if (!first) {
                out.push_back(',');
            }
            first = false;
            py_json(x, out);
        }
        out.push_back(']');
        break;
    }
    case Json::value_t::object: {
        out.push_back('{');
        bool first = true;
        for (const auto & [k, x] : v.items()) {
            if (!first) {
                out.push_back(',');
            }
            first = false;
            py_json_str(k, out);
            out.push_back(':');
            py_json(x, out);
        }
        out.push_back('}');
        break;
    }
    default: out += "null"; break;
    }
}

// Python truthiness of a json.loads value (the `a or b` of protocol.py:302)
bool py_truthy(const Json & v) {
    switch (v.type()) {
    case Json::value_t::null: return false;
    case Json::value_t::boolean: return v.get<bool>();
    case Json::value_t::number_integer: return v.get<int64_t>() != 0;
    case Json::value_t::number_unsigned: return v.get<uint64_t>() != 0;
    case Json::value_t::number_float: return v.get<double>() != 0;
    case Json::value_t::string: return !v.get_ref<const std::string &>().empty();
    case Json::value_t::array:
    case Json::value_t::object: return !v.empty();
    default: return false;
    }
}

// dict.get(key) of a JSON object: nullptr for a missing key or a non-object container
const Json * get(const Json & obj, const char * key) {
    if (!obj.is_object()) {
        return nullptr;
    }
    const auto it = obj.find(key);
    return it == obj.end() ? nullptr : &*it;
}

const Json * get_object(const Json & obj, const char * key) {
    const Json * v = get(obj, key);
    return v && v->is_object() ? v : nullptr;
}

std::string cap400(const std::string & s) { return cp_prefix(s, 400); }

// ---- base64 --------------------------------------------------------------------------------------

constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

int b64_value(unsigned char c) {
    if (c >= 'A' && c <= 'Z') {
        return c - 'A';
    }
    if (c >= 'a' && c <= 'z') {
        return c - 'a' + 26;
    }
    if (c >= '0' && c <= '9') {
        return c - '0' + 52;
    }
    if (c == '+') {
        return 62;
    }
    if (c == '/') {
        return 63;
    }
    return 64;
}

}  // namespace

// ---- code points ---------------------------------------------------------------------------------

std::u32string utf8_to_u32(const std::string & s) { return decode(s); }

std::string u32_to_utf8(const std::u32string & s) { return encode(s); }

size_t cp_len(const std::string & s) { return decode(s).size(); }

std::string cp_prefix(const std::string & s, size_t n) {
    U32 u = decode(s);
    if (u.size() > n) {
        u.resize(n);
    }
    return encode(u);
}

// ---- TTS text ------------------------------------------------------------------------------------

std::string clean_for_tts(const std::string & text) { return encode(clean_u(decode(text))); }

bool has_speakable(const std::string & text) { return speakable(decode(text)); }

PopResult pop_tts_chunk(const std::string & buffer, bool first_chunk, const ChunkParams & p) {
    const PopU r = pop_u(decode(buffer), first_chunk, p);
    return PopResult{encode(r.chunk), encode(r.rest)};
}

PopResult pop_tts_chunk_streaming(const std::string & buffer, bool first_chunk, const ChunkParams & p) {
    // Complete URL tokens leave the buffer before the cut search: a cut inside one would leave its
    // tail unmatched and spoken (Py bug #4).  A token that reaches the buffer end, or a scheme still
    // being typed there, may still grow: it stays in `rest`, and the cut search sees only what
    // precedes it.  The token ends at the first non-ASCII code point (stream_url_end), so the hold
    // lasts only while the URL itself is arriving.
    size_t open_at = kNone;
    const U32 head = strip_stream_urls(decode(buffer), open_at);
    if (open_at == kNone) {
        open_at = url_prefix_start(head);
    }
    if (open_at == kNone) {
        const PopU r = pop_u(head, first_chunk, p);
        return PopResult{encode(r.chunk), encode(r.rest)};
    }
    const PopU r = pop_u(U32V(head).substr(0, open_at), first_chunk, p);
    return PopResult{encode(r.chunk), encode(r.rest) + encode(U32V(head).substr(open_at))};
}

std::vector<std::string> split_for_tts(const std::string & text, int first_max, int next_max, int clause_min) {
    // text.py:280-314
    std::vector<std::string> chunks;
    U32 buffer = clean_u(decode(text));
    if (buffer.empty()) {
        return chunks;
    }
    ChunkParams p;
    p.first_hard_max = first_max;
    p.next_hard_max = next_max;
    p.next_clause_min = clause_min;
    bool first = true;
    while (!blank(buffer)) {
        PopU r = pop_u(buffer, first, p);
        if (r.chunk.empty()) {
            break;
        }
        if (speakable(r.chunk)) {
            chunks.push_back(encode(r.chunk));
        }
        buffer = std::move(r.rest);
        first = false;
    }
    const U32 tail = strip(buffer);
    if (!tail.empty() && speakable(tail)) {
        chunks.push_back(encode(tail));
    }
    return chunks;
}

// session.py:1250-1269 (the delta loop of _stream_speech) and 1513-1520 (_synthesize_into's clean)
std::vector<std::string> TtsChunker::push(const std::string & delta) {
    std::vector<std::string> out;
    if (delta.empty()) {
        return out;  // session.py:1252-1253
    }
    buffer_ += delta;
    for (;;) {
        PopResult r = pop_tts_chunk_streaming(buffer_, first_, p_);
        // the leading noise pop strips is gone from the buffer even when no chunk comes out
        buffer_ = std::move(r.rest);
        if (r.chunk.empty()) {
            break;
        }
        std::string c = clean_for_tts(r.chunk);
        if (!c.empty()) {
            out.push_back(std::move(c));
        }
        first_ = false;  // also after a chunk that cleans to nothing (session.py:1269)
    }
    return out;
}

// session.py:1270-1273
std::vector<std::string> TtsChunker::flush() {
    std::vector<std::string> out;
    // The stream has ended, so a URL token still open at the buffer end is complete: it goes like the
    // others (FIX #4).  Python's clean_for_tts in split_for_tts would drop it too, except a bare
    // "https://" or "www.", which it would read out.  A buffer with no token is passed on unchanged.
    size_t open_at = kNone;
    U32 rest = strip_stream_urls(decode(buffer_), open_at);
    if (open_at != kNone) {
        rest.resize(open_at);
    }
    if (!blank(rest)) {
        for (const std::string & chunk : split_for_tts(encode(rest))) {
            std::string c = clean_for_tts(chunk);
            if (!c.empty()) {
                out.push_back(std::move(c));
            }
        }
    }
    buffer_.clear();
    return out;
}

bool is_stop_command(const std::string & text) {
    // text.py:59-61 (clean_for_tts already strips)
    const U32 cleaned = clean_u(decode(text));
    if (cleaned.empty() || cleaned.size() > 16) {
        return false;
    }
    // text.py:65-67: leading fillers off, then the stop regex
    size_t i = 0;
    while (i < cleaned.size() && stop_filler(cleaned[i])) {
        i++;
    }
    if (stop_regex_match(U32V(cleaned).substr(i))) {
        return true;
    }
    // text.py:68-82: trailing punctuation/particles off, then a stop phrase at the end
    size_t e = cleaned.size();
    while (e > 0 && stop_trail(cleaned[e - 1])) {
        e--;
    }
    const U32V tail = U32V(cleaned).substr(0, e);
    static constexpr U32V kPhrases[] = {
        U"不用讲了", U"不用说了", U"别讲了", U"别说了", U"不要讲了", U"不要说了", U"停一下", U"停下来", U"停下", U"不听了",
    };
    for (U32V p : kPhrases) {
        if (ends_with(tail, p)) {
            return true;
        }
    }
    return false;
}

// ---- ASR hotwords / extensions -------------------------------------------------------------------

bool is_hotword_echo(const std::string & text, const std::vector<std::string> & hotwords) {
    // asr.py:59-60 _normalize_echo: casefold, then drop [\s\W_]+, i.e. keep the str.isalnum code points
    // (alnum_fold, Phase 4: moved out of this function unchanged)
    auto normalize = [](const U32 & s) { return alnum_fold_u(s); };
    // asr.py:73-91
    std::vector<U32> terms;
    for (const std::string & h : hotwords) {
        U32 t = strip(decode(h));
        if (!t.empty()) {
            terms.push_back(std::move(t));
        }
    }
    if (terms.size() < 3) {
        return false;
    }
    U32 remainder = normalize(decode(text));
    if (remainder.empty()) {
        return false;
    }
    int hits = 0;
    for (const U32 & term : terms) {
        const U32 token = normalize(term);
        if (token.empty()) {
            continue;
        }
        const size_t at = remainder.find(token);
        if (at != U32::npos) {
            hits++;
            remainder.erase(at, token.size());
        }
    }
    if (hits < 3) {
        return false;
    }
    // asr.py:38 _ECHO_PREFIXES, removed in this order
    for (U32V prefix : {U32V(U"technicalterms"), U32V(U"hotwords"), U32V(U"terms"), U32V(U"专有名词"), U32V(U"热词")}) {
        remainder = remove_all(remainder, prefix);
    }
    return remainder.size() <= 2;
}

bool is_self_echo(const std::string & heard, const std::string & spoken) {
    U32 h = alnum_fold_u(decode(heard));
    U32 s = alnum_fold_u(decode(spoken));
    if (h.size() >= 4 && s.find(h) != U32::npos) {
        return true;
    }
    if (h.size() < 4) {
        U32 clause;
        for (char32_t c : decode(spoken) + U"。") {
            if (!is_phrase_stop(c)) {
                alnum_fold_append(c, clause);
            } else if (!clause.empty() && clause == h) {
                return true;
            } else {
                clause.clear();
            }
        }
        return false;
    }
    // The ASR often mixes up the unstressed particles ("天气呀" -> "天气啊", "一下哦" -> "一下").
    constexpr U32V kParticles = U"啊呀哦噢喔呢嘛吧吗啦哈嗯呃哎诶唉哇咯";
    for (U32 * t : {&h, &s}) {
        t->erase(std::remove_if(t->begin(), t->end(), [&](char32_t c) { return kParticles.find(c) != U32V::npos; }),
                 t->end());
    }
    if (h.size() < 4) {
        return false;
    }
    if (s.find(h) != U32::npos) {
        return true;
    }
    const size_t allowed = h.size() / 8;
    if (allowed == 0) {
        return false;
    }
    // Edit distance of h to its best substring of s: a free start (row 0 is all zeros) and a free end (the minimum
    // of the last row).
    std::vector<size_t> prev(s.size() + 1, 0), cur(s.size() + 1, 0);
    for (size_t i = 1; i <= h.size(); ++i) {
        cur[0] = i;
        for (size_t j = 1; j <= s.size(); ++j) {
            const size_t change = prev[j - 1] + (h[i - 1] == s[j - 1] ? 0 : 1);
            cur[j] = std::min({change, prev[j] + 1, cur[j - 1] + 1});
        }
        std::swap(prev, cur);
    }
    return *std::min_element(prev.begin(), prev.end()) <= allowed;
}

// ---- Phase 4: the pre-emptive phrase (plan §2.6-2.9; phase4_interfaces.md §5.2) ---------------------

bool is_phrase_stop(char32_t c) { return is_punct(c); }

const char * phrase_step_name(PhraseStep s) {
    switch (s) {
        case PhraseStep::Continue: return "continue";
        case PhraseStep::Punct: return "punct";
        case PhraseStep::Eog: return "eog";
        case PhraseStep::Cap: return "cap";
    }
    return "?";
}

PhraseStep phrase_step(const std::vector<std::string> & pieces, bool eog, int max_tokens, std::string & out) {
    // utf8_stream_decode's output is well formed, so every unit below is one real code point
    const std::string text = utf8_stream_decode(pieces);
    for (size_t i = 0; i < text.size();) {
        char32_t c;
        i += utf8_unit(text, i, c);
        if (is_phrase_stop(c)) {
            out = text.substr(0, i);
            return PhraseStep::Punct;
        }
    }
    if (eog) {
        out = text;
        return PhraseStep::Eog;
    }
    if ((long) pieces.size() >= (long) max_tokens) {
        out = text;
        return PhraseStep::Cap;
    }
    out.clear();
    return PhraseStep::Continue;
}

std::u32string alnum_fold(const std::string & s) { return alnum_fold_u(decode(s)); }

std::string preempt_phrase(const std::string & raw, std::string * why) {
    // S0.1 think spans and tags
    const U32 t = strip_think(decode(raw));
    // S0.2 (A3): non-printable code points that are not whitespace (whitespace is clean_for_tts's job)
    U32 a;
    a.reserve(t.size());
    for (char32_t c : t) {
        if (is_printable(c) || is_space(c)) {
            a.push_back(c);
        }
    }
    // S0.3 clean_for_tts, S0.4 the trailing stop/space run
    U32 core = strip_phrase_tail(clean_u(a));
    // P = core + "，" goes to the TTS uncleaned, so it must be a fixed point of clean_for_tts (the contract's
    // property).  clean_u is not idempotent where removing a markdown or So code point joins a URL, or where
    // a trailing bare scheme ("www.", "https://") takes the appended "，" as its \S+: repeat 3-4 until it is.
    // Every repeat removes a URL token (>= 5 code points), so core shrinks strictly; the guard cannot fire.
    for (;;) {
        U32 p = core;
        p.push_back(U'，');
        const U32 c = clean_u(p);
        if (c == p) {
            break;
        }
        U32 next = strip_phrase_tail(c);
        if (next.size() >= core.size()) {
            core.clear();  // unreachable (see above); fails S1
            break;
        }
        core = std::move(next);
    }
    const U32 folded = alnum_fold_u(core);
    static constexpr U32V kInter(kInterjections, std::size(kInterjections) - 1);
    const char * reason = nullptr;
    if (folded.empty()) {
        reason = "S1";
    } else if (core.size() > kPhraseMaxChars) {
        reason = "S2";
    } else if (folded.size() < 2 ||
               std::all_of(folded.begin(), folded.end(), [](char32_t c) { return kInter.find(c) != U32V::npos; })) {
        reason = "S3";
    }
    if (reason) {
        if (why) {
            *why = reason;
        }
        return std::string();
    }
    if (why) {
        why->clear();
    }
    core.push_back(U'，');
    return encode(core);
}

bool preempt_phrase_guard(const std::string & phrase, const std::string & transcript, std::string * why) {
    if (why) {
        why->clear();
    }
    if (phrase.empty()) {
        return false;
    }
    const U32 pu = decode(phrase);
    for (char32_t c : pu) {
        if (c == 0xFFFD) {
            if (why) *why = "G3";
            return false;
        }
        if (c >= U'0' && c <= U'9' && transcript.find((char) c) == std::string::npos) {
            if (why) *why = "G1";
            return false;
        }
    }
    const U32 pf = alnum_fold_u(pu);
    const U32 tf = alnum_fold_u(decode(transcript));
    if (pf.size() >= 5 && !tf.empty() && tf.find(pf) != U32::npos && pf.size() * 100 >= tf.size() * 65) {
        if (why) *why = "G2";
        return false;
    }
    return true;
}

std::string continuation_note(const std::string & p) {
    if (p.empty()) {
        return std::string();
    }
    return "（你已经说出了「" + p + "」，请从这句话后面直接接着说，不要重复。）";
}

const char * dedup_outcome_name(DedupOutcome o) {
    switch (o) {
        case DedupOutcome::None: return "none";
        case DedupOutcome::Hit: return "hit";
        case DedupOutcome::ShortDrop: return "short_drop";
        case DedupOutcome::Miss: return "miss";
        case DedupOutcome::NoText: return "no_text";
        case DedupOutcome::Failed: return "failed";
    }
    return "?";
}

bool is_dedup_skip(char32_t c) {
    return is_space(c) || is_punct(c) || kMarkdown.find(c) != U32V::npos || kDedupClosing.find(c) != U32V::npos;
}

PhraseDedup::PhraseDedup(std::string phrase) : p_(alnum_fold(phrase)) {
    state_ = p_.empty() ? State::Passing : State::Holding;
}

std::string PhraseDedup::push(const std::string & delta) {
    if (state_ == State::Passing) {
        if (diag_) {
            diag_feed(delta);
        }
        return delta;
    }
    if (state_ == State::Skipping) {
        return skip(delta);
    }
    if (outcome_ != DedupOutcome::None) {
        return std::string();  // finish()/fail() already ended the stream while holding
    }
    held_ += delta;
    const size_t np = p_.size();
    while (folded_to_ < held_.size()) {
        char32_t c;
        bool cut = false;
        const size_t len = utf8_unit(held_, folded_to_, c, &cut);
        if (cut) {
            break;  // an unfinished sequence at the end: wait for its bytes (as U+FFFD it is not alnum anyway)
        }
        const size_t before = h_.size();  // < np: a decision ends the loop
        alnum_fold_append(c, h_);
        folded_to_ += len;
        for (size_t i = before; i < h_.size() && i < np; i++) {
            if (h_[i] != p_[i]) {
                return miss((int) i);
            }
        }
        if (h_.size() > np) {
            return miss((int) np);  // a casefold expansion straddling n (F13): h[0:n] == p
        }
        if (h_.size() == np) {
            outcome_ = DedupOutcome::Hit;
            state_ = State::Skipping;
            const std::string rest = held_.substr(folded_to_);
            drop_held();
            return skip(rest);
        }
    }
    return std::string();
}

void PhraseDedup::finish() {
    if (state_ == State::Holding && outcome_ == DedupOutcome::None) {
        outcome_ = h_.empty() ? DedupOutcome::NoText : DedupOutcome::ShortDrop;
        drop_held();
    }
    diag_ = false;  // the stream is over: miss_contains keeps what it has seen
    diag_buf_.clear();
    skip_buf_.clear();  // an unfinished sequence the stream never completed (finish never releases, A4)
}

void PhraseDedup::fail() {
    if (state_ == State::Holding && outcome_ == DedupOutcome::None) {
        outcome_ = DedupOutcome::Failed;
        drop_held();
    }
    diag_ = false;
    diag_buf_.clear();
    skip_buf_.clear();
}

std::string PhraseDedup::skip(const std::string & s) {
    // the bytes of a sequence the previous delta cut off go in front (Holding's rule: wait for the rest)
    std::string joined;
    const std::string * in = &s;
    if (!skip_buf_.empty()) {
        joined = std::move(skip_buf_);
        skip_buf_.clear();
        joined += s;
        in = &joined;
    }
    for (size_t i = 0; i < in->size();) {
        char32_t c;
        bool cut = false;
        const size_t len = utf8_unit(*in, i, c, &cut);
        if (cut) {
            // an unfinished sequence at the end: a skip code point or not, only its next bytes tell
            skip_buf_ = in->substr(i);
            return std::string();
        }
        if (!is_dedup_skip(c)) {  // an invalid run (U+FFFD) is not in the set either
            state_ = State::Passing;
            return in->substr(i);
        }
        i += len;
    }
    return std::string();
}

std::string PhraseDedup::miss(int lcp) {
    outcome_ = DedupOutcome::Miss;
    state_ = State::Passing;
    miss_lcp_ = lcp;
    // miss_contains: keep folding from where the hold stopped, through later deltas, up to 2n code points
    diag_ = true;
    diag_fold_ = h_;
    const std::string rest = held_.substr(folded_to_);
    std::string out = std::move(held_);
    drop_held();
    diag_feed(rest);
    return out;
}

void PhraseDedup::diag_feed(const std::string & bytes) {
    const size_t want = 2 * p_.size();
    diag_buf_ += bytes;
    size_t i = 0;
    while (i < diag_buf_.size() && diag_fold_.size() < want) {
        char32_t c;
        bool cut = false;
        const size_t len = utf8_unit(diag_buf_, i, c, &cut);
        if (cut) {
            break;
        }
        alnum_fold_append(c, diag_fold_);
        i += len;
    }
    diag_buf_.erase(0, i);
    if (diag_fold_.size() >= want) {
        diag_fold_.resize(want);
        diag_ = false;
        diag_buf_.clear();
    }
    miss_contains_ = diag_fold_.find(p_) != U32::npos;
}

void PhraseDedup::drop_held() {
    held_.clear();
    h_.clear();
    folded_to_ = 0;
}

std::optional<std::vector<std::string>> parse_hotwords(const Json & raw) {
    // asr.py:46-56
    std::vector<std::string> out;
    if (raw.is_array()) {
        for (const auto & item : raw) {
            std::string s = py_strip(py_str(item));
            if (!s.empty()) {
                out.push_back(std::move(s));
            }
        }
        return out;
    }
    if (raw.is_string()) {
        // re.split(r"[|,，、;；\n]+"), each part stripped, blanks dropped: splitting at every separator
        // gives the same terms (the extra parts are empty and dropped)
        const U32 s = decode(raw.get_ref<const std::string &>());
        const U32V seps = U"|,，、;；\n";
        size_t start = 0;
        for (size_t i = 0; i <= s.size(); i++) {
            if (i == s.size() || seps.find(s[i]) != U32V::npos) {
                const U32 part = strip(U32V(s).substr(start, i - start));
                if (!part.empty()) {
                    out.push_back(encode(part));
                }
                start = i + 1;
            }
        }
        return out;
    }
    return std::nullopt;
}

std::optional<AsrOverride> asr_override_from(const Json & event, const Json & session) {
    // session.py:408-430
    for (const Json * container : {&event, &session}) {
        const Json * extension = get_object(*container, "extension");
        const Json * asr = extension ? get_object(*extension, "asr") : nullptr;
        const Json * extra = asr ? get_object(*asr, "extra") : nullptr;
        if (!extra) {
            continue;
        }
        if (const Json * hw = get(*extra, "hotwords")) {
            auto terms = parse_hotwords(*hw);
            if (!terms) {
                return std::nullopt;
            }
            AsrOverride o;
            // CHG (§4.5.1): capped like the context form, because the ASR n_ctx is sized for 400 chars
            o.context = cap400(asr_context_from_hotwords(*terms));
            o.hotwords = std::move(*terms);
            return o;
        }
        if (const Json * ctx = get(*extra, "context")) {
            if (!ctx->is_string()) {
                return std::nullopt;
            }
            AsrOverride o;
            o.context = cap400(py_strip(ctx->get_ref<const std::string &>()));
            return o;
        }
    }
    return std::nullopt;
}

std::optional<std::string> preempt_system_prompt_from(const Json & event, const Json & session) {
    for (const Json * container : {&event, &session}) {
        const Json * extension = get_object(*container, "extension");
        const Json * preempt = extension ? get_object(*extension, "preempt") : nullptr;
        if (!preempt) {
            continue;
        }
        const Json * sp = get(*preempt, "system_prompt");
        if (!sp) {
            const Json * extra = get_object(*preempt, "extra");
            sp = extra ? get(*extra, "system_prompt") : nullptr;
        }
        if (!sp || !sp->is_string()) {
            continue;
        }
        std::string s = py_strip(sp->get_ref<const std::string &>());
        if (s.empty()) {
            return std::nullopt;
        }
        constexpr size_t kMaxPreemptPromptCp = 1500;
        if (cp_len(s) > kMaxPreemptPromptCp) {
            s = cp_prefix(s, kMaxPreemptPromptCp);
        }
        return s;
    }
    return std::nullopt;
}

std::map<std::string, std::string> lookup_tools_from(const Json & event, const Json & session) {
    std::map<std::string, std::string> out;
    for (const Json * container : {&event, &session}) {
        const Json * extension = get_object(*container, "extension");
        const Json * lookup = extension ? get_object(*extension, "lookup") : nullptr;
        const Json * tools = lookup ? get_object(*lookup, "tools") : nullptr;
        if (!tools) {
            continue;
        }
        constexpr size_t kMaxFillerCp = 40;
        for (auto it = tools->begin(); it != tools->end(); ++it) {
            const std::string name = py_strip(it.key());
            if (name.empty() || !it.value().is_string()) {
                continue;
            }
            const std::string filler = py_strip(it.value().get_ref<const std::string &>());
            out[name] = cp_len(filler) > kMaxFillerCp ? cp_prefix(filler, kMaxFillerCp) : filler;
        }
        break;
    }
    return out;
}

bool py_truthy_flag(const Json & v) {
    // session.py:51-59
    switch (v.type()) {
    case Json::value_t::boolean: return v.get<bool>();
    case Json::value_t::number_integer: return v.get<int64_t>() != 0;
    case Json::value_t::number_unsigned: return v.get<uint64_t>() != 0;
    case Json::value_t::number_float: return v.get<double>() != 0;  // NaN != 0 is true, as in Python
    case Json::value_t::string: {
        // str.strip().lower(): gen_text_tables.py asserts that no non-ASCII code point lower()s into
        // these ASCII words, so ASCII lower-casing is exact for the comparison
        std::string s = py_strip(v.get_ref<const std::string &>());
        for (char & c : s) {
            if ((unsigned char) c >= 0x80) {
                return false;
            }
            if (c >= 'A' && c <= 'Z') {
                c = (char) (c - 'A' + 'a');
            }
        }
        return s == "1" || s == "true" || s == "yes" || s == "on";
    }
    default: return false;
    }
}

bool full_duplex_requested(const Json & event, const Json & session) {
    // session.py:449-470: extension.audio.input first, then audio.input, of the event, then the session
    auto read_input = [](const Json & container) {
        const Json * audio = get_object(container, "audio");
        const Json * input = audio ? get_object(*audio, "input") : nullptr;
        const Json * flag = input ? get(*input, "full_duplex") : nullptr;
        return flag && py_truthy_flag(*flag);
    };
    bool detected = false;
    for (const Json * container : {&event, &session}) {
        if (!container->is_object()) {
            continue;
        }
        if (const Json * extension = get_object(*container, "extension")) {
            detected = read_input(*extension) || detected;
        }
        detected = read_input(*container) || detected;
    }
    return detected;
}

std::string py_str(const Json & v) { return py_str_impl(v, false); }

// ---- client frames (review R1, R2) -----------------------------------------------------------------

namespace {

#if JSON_DIAGNOSTICS
#error "FrameBuilder does not maintain the JSON_DIAGNOSTICS parent pointers"
#endif

// nlohmann 3.12.0 json_sax_dom_parser (json.hpp:8826-9000), which Json::parse(text, nullptr, false) runs,
// with two changes: a key is looked up through a hash index once its object has kIndexFrom keys
// (ordered_map::operator[] scans every key), and an array/object nested deeper than max_depth stops the
// parse.  Values land where the DOM parser puts them: a duplicate key keeps its slot and takes the new
// value (ordered_map::operator[] then assignment), an array element is appended.
class FrameBuilder {
public:
    using number_integer_t = Json::number_integer_t;
    using number_unsigned_t = Json::number_unsigned_t;
    using number_float_t = Json::number_float_t;
    using string_t = Json::string_t;
    using binary_t = Json::binary_t;

    FrameBuilder(Json & root, int max_depth) : root_(root), max_depth_(max_depth) {}

    bool null() {
        put(Json(nullptr));
        return true;
    }
    bool boolean(bool v) {
        put(Json(v));
        return true;
    }
    bool number_integer(number_integer_t v) {
        put(Json(v));
        return true;
    }
    bool number_unsigned(number_unsigned_t v) {
        put(Json(v));
        return true;
    }
    bool number_float(number_float_t v, const string_t &) {
        put(Json(v));
        return true;
    }
    bool string(string_t & v) {
        put(Json(std::move(v)));  // the lexer clears its token buffer before the next token
        return true;
    }
    bool binary(binary_t &) {
        return false;  // the JSON lexer never produces one
    }
    bool start_object(std::size_t) { return open(Json::value_t::object); }
    bool start_array(std::size_t) { return open(Json::value_t::array); }
    bool end_object() {
        stack_.pop_back();
        return true;
    }
    bool end_array() {
        stack_.pop_back();
        return true;
    }
    bool key(string_t & k) {
        Level & lv = stack_.back();
        Json::object_t & o = lv.v->get_ref<Json::object_t &>();
        if (o.size() < kIndexFrom) {
            for (auto & kv : o) {
                if (kv.first == k) {
                    slot_ = &kv.second;
                    return true;
                }
            }
        } else {
            if (lv.index.empty()) {
                lv.index.reserve(o.size() * 2);
                size_t i = 0;
                for (const auto & kv : o) {
                    lv.index.emplace(kv.first, i++);
                }
            }
            const auto it = lv.index.find(k);
            if (it != lv.index.end()) {
                slot_ = &(o.begin() + (std::ptrdiff_t) it->second)->second;
                return true;
            }
            lv.index.emplace(k, o.size());
        }
        o.Container::emplace_back(std::move(k), nullptr);  // no key scan: k is new
        slot_ = &o.back().second;
        return true;
    }
    template <class Exception>
    bool parse_error(std::size_t, const std::string &, const Exception &) {
        return false;
    }

    bool too_deep() const { return too_deep_; }

private:
    static constexpr size_t kIndexFrom = 16;
    struct Level {
        Json * v;                                        // the open array/object, inside its parent
        std::unordered_map<std::string, size_t> index;  // key -> position, from kIndexFrom keys on
    };

    // The parent of an open container never grows while the container is open, so the Json * in
    // stack_ and slot_ stay valid until their container closes.
    Json * put(Json && v) {
        if (stack_.empty()) {
            root_ = std::move(v);
            return &root_;
        }
        Json & parent = *stack_.back().v;
        if (parent.is_array()) {
            Json::array_t & a = parent.get_ref<Json::array_t &>();
            a.push_back(std::move(v));
            return &a.back();
        }
        *slot_ = std::move(v);
        return slot_;
    }
    bool open(Json::value_t t) {
        if ((int) stack_.size() >= max_depth_) {
            too_deep_ = true;
            return false;
        }
        Json * v = put(Json(t));
        stack_.push_back(Level{v, {}});
        return true;
    }

    Json & root_;
    const int max_depth_;
    std::vector<Level> stack_;
    Json * slot_ = nullptr;  // the value of the last key, in the innermost open object
    bool too_deep_ = false;
};

}  // namespace

FrameParse parse_frame(const std::string & text, Json & out, int max_depth) {
    out = Json();
    FrameBuilder b(out, max_depth);
    const bool ok = Json::sax_parse(text, &b, Json::input_format_t::json, true, false);
    if (ok) {
        return FrameParse::Ok;
    }
    out = Json(Json::value_t::discarded);
    return b.too_deep() ? FrameParse::TooDeep : FrameParse::Malformed;
}

// ---- session.create / LLM / tools ----------------------------------------------------------------

namespace {

// prompts.py:20-27 VOICE_RULES, byte-exact (the selftest compares the prompt's sha256 with Python's)
constexpr char kVoiceRules[] = R"EB(【实时语音与输出规则（与人格无关）】
1. 每次回复 1–2 句，口语化，不超过 60 个汉字。
2. 不要 Markdown、列表、标题、代码块、括号动作、表情符号、舞台说明。
3. 不要提“专家/工具/照片/API/模型”；不要解释推理过程。
4. 需要看用户眼前画面时调用 look_and_ask；不要猜。
5. 不要调用 ask_expert（该工具在本后端不可用）；复杂问题直接简短回答或说明。
6. 句末要顺口，避免长串数字、英文缩写和生僻符号。
7. 回答涉及自身身体、外貌或穿着的问题时，以人格设定中的描述为准；设定里写了鞋、袜、衣物等穿戴，就按有相应的身体部位来回答，不要用现实物种的常识否认设定。)EB";

constexpr char kNeutralInstructions[] = "你是一个语音助手。";  // prompts.py:18

}  // namespace

std::string build_system_prompt(const std::string & instructions) {
    // prompts.py:37-39: instructions byte-exact unless whitespace-only
    const bool empty = blank(decode(instructions));
    std::string out = empty ? std::string(kNeutralInstructions) : instructions;
    out += "\n\n";
    out += kVoiceRules;
    return out;
}

TextFingerprint instructions_fingerprint(const std::string & instructions) {
    // prompts.py:48-50
    TextFingerprint f;
    f.chars = cp_len(instructions);
    f.bytes = instructions.size();
    f.sha256_8 = sha256_hex(instructions).substr(0, 8);
    return f;
}

std::string sha256_hex(const std::string & bytes) {
    unsigned char md[EVP_MAX_MD_SIZE];
    unsigned int len = 0;
    if (EVP_Digest(bytes.data(), bytes.size(), md, &len, EVP_sha256(), nullptr) != 1) {
        return std::string();
    }
    static const char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(len * 2);
    for (unsigned int i = 0; i < len; i++) {
        out.push_back(hex[md[i] >> 4]);
        out.push_back(hex[md[i] & 0x0F]);
    }
    return out;
}

Json convert_tools(const Json & volc_tools) {
    // tools.py:13-37
    Json result = Json::array();
    if (!volc_tools.is_array()) {
        return result;
    }
    for (const auto & item : volc_tools) {
        if (!item.is_object()) {
            continue;
        }
        const Json * name = get(item, "name");
        if (!name || !name->is_string()) {
            continue;
        }
        const std::string stripped = py_strip(name->get_ref<const std::string &>());
        if (stripped.empty() || stripped == "ask_expert") {
            continue;
        }
        Json function = Json::object();
        function["name"] = stripped;
        const Json * description = get(item, "description");
        function["description"] = description ? *description : Json("");  // item.get("description", "")
        const Json * parameters = get(item, "parameters");
        if (parameters && parameters->is_object()) {
            function["parameters"] = *parameters;
        } else {
            Json def = Json::object();
            def["type"] = "object";
            def["properties"] = Json::object();
            function["parameters"] = std::move(def);
        }
        Json entry = Json::object();
        entry["type"] = "function";
        entry["function"] = std::move(function);
        result.push_back(std::move(entry));
    }
    return result;
}

std::set<std::string> available_tool_names(const Json & openai_tools) {
    // tools.py:40-46 (a non-dict item would raise in Python; it cannot come out of convert_tools)
    std::set<std::string> names;
    if (!openai_tools.is_array()) {
        return names;
    }
    for (const auto & item : openai_tools) {
        const Json * function = get_object(item, "function");
        const Json * name = function ? get(*function, "name") : nullptr;
        if (name && name->is_string()) {
            names.insert(name->get<std::string>());
        }
    }
    return names;
}

std::string json_arguments(const Json & v) {
    // tools.py:49-52
    if (v.is_string()) {
        return v.get<std::string>();
    }
    std::string out;
    py_json(v, out);
    return out;
}

std::vector<ToolResult> extract_tool_results(const Json & event) {
    // protocol.py:287-316
    std::vector<ToolResult> results;
    const Json * items = get(event, "items");
    if (!items || !items->is_array()) {
        return results;
    }
    for (const auto & item : *items) {
        if (!item.is_object()) {
            continue;
        }
        const Json * role = get(item, "role");
        if (!role || !role->is_string() || role->get_ref<const std::string &>() != "tool") {
            continue;
        }
        // item.get("call_id") or item.get("id"): a falsy call_id (None, "", 0, [] ...) falls back to id
        const Json * call_id = get(item, "call_id");
        if (!call_id || !py_truthy(*call_id)) {
            call_id = get(item, "id");
        }
        if (!call_id || !call_id->is_string() || call_id->get_ref<const std::string &>().empty()) {
            continue;
        }
        std::string text;
        if (const Json * content = get(item, "content")) {
            if (content->is_array()) {
                for (const auto & part : *content) {
                    const Json * t = get(part, "text");
                    if (t && t->is_string()) {
                        text += t->get_ref<const std::string &>();
                    }
                }
            } else if (content->is_string()) {
                text = content->get<std::string>();
            }
        }
        text = py_strip(text);
        if (text.empty()) {
            text = "ok";
        }
        results.push_back(ToolResult{call_id->get<std::string>(), std::move(text)});
    }
    return results;
}

std::string extract_audio_b64(const Json & event) {
    // protocol.py:319-329
    for (const char * key : {"audio", "delta", "data"}) {
        const Json * v = get(event, key);
        if (v && v->is_string()) {
            return v->get<std::string>();
        }
    }
    return std::string();
}

std::string extract_text(const Json & event) {
    // protocol.py:332-334
    const Json * v = get(event, "text");
    return v && v->is_string() ? v->get<std::string>() : std::string();
}

// ---- base64 --------------------------------------------------------------------------------------

bool b64_decode_lenient(const std::string & in, std::string & out) {
    out.clear();
    // base64.b64decode(str): str.encode("ascii") first, so any non-ASCII character is a ValueError,
    // which session.py:554-557 treats like binascii.Error
    for (char ch : in) {
        if ((unsigned char) ch >= 0x80) {
            return false;
        }
    }
    // binascii.a2b_base64(strict_mode=False) (Modules/binascii.c): bytes outside the alphabet are
    // skipped; '=' counts only once two data characters of the quad are in, and a full pad ends the
    // input there; a quad left with 1 data character, or 2-3 without their pads, is an error
    out.reserve(in.size() / 4 * 3 + 3);
    int quad_pos = 0, pads = 0;
    unsigned leftchar = 0;
    for (char ch : in) {
        const auto c = (unsigned char) ch;
        if (c == '=') {
            if (quad_pos >= 2 && quad_pos + ++pads >= 4) {
                return true;
            }
            continue;
        }
        const int v = b64_value(c);
        if (v >= 64) {
            continue;
        }
        pads = 0;
        switch (quad_pos) {
        case 0:
            quad_pos = 1;
            leftchar = (unsigned) v;
            break;
        case 1:
            quad_pos = 2;
            out.push_back((char) ((leftchar << 2) | ((unsigned) v >> 4)));
            leftchar = (unsigned) v & 0x0F;
            break;
        case 2:
            quad_pos = 3;
            out.push_back((char) ((leftchar << 4) | ((unsigned) v >> 2)));
            leftchar = (unsigned) v & 0x03;
            break;
        default:
            quad_pos = 0;
            out.push_back((char) ((leftchar << 6) | (unsigned) v));
            leftchar = 0;
            break;
        }
    }
    if (quad_pos != 0) {
        out.clear();
        return false;
    }
    return true;
}

std::string b64_encode(const void * data, size_t n) {
    const auto * p = (const unsigned char *) data;
    std::string out;
    out.reserve((n + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 3 <= n; i += 3) {
        const unsigned v = ((unsigned) p[i] << 16) | ((unsigned) p[i + 1] << 8) | p[i + 2];
        out.push_back(kB64[(v >> 18) & 63]);
        out.push_back(kB64[(v >> 12) & 63]);
        out.push_back(kB64[(v >> 6) & 63]);
        out.push_back(kB64[v & 63]);
    }
    if (n - i == 1) {
        const unsigned v = (unsigned) p[i] << 16;
        out.push_back(kB64[(v >> 18) & 63]);
        out.push_back(kB64[(v >> 12) & 63]);
        out += "==";
    } else if (n - i == 2) {
        const unsigned v = ((unsigned) p[i] << 16) | ((unsigned) p[i + 1] << 8);
        out.push_back(kB64[(v >> 18) & 63]);
        out.push_back(kB64[(v >> 12) & 63]);
        out.push_back(kB64[(v >> 6) & 63]);
        out.push_back('=');
    }
    return out;
}

}  // namespace eb
