#include "asr_text.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <utility>

namespace eb {

namespace {

const char kAsrTextTag[] = "<asr_text>";
const char kReplacement[] = "\xEF\xBF\xBD";  // U+FFFD

struct NfcClassRange { uint32_t first, last; uint8_t ccc; };
struct NfcDecomp { uint32_t cp, first, second; uint8_t composes; };
#include "asr_nfc_tables.inc"

// UAX #15 Hangul: syllables are composed and decomposed arithmetically
constexpr uint32_t kSBase = 0xAC00, kLBase = 0x1100, kVBase = 0x1161, kTBase = 0x11A7;
constexpr uint32_t kLCount = 19, kVCount = 21, kTCount = 28, kNCount = kVCount * kTCount, kSCount = kLCount * kNCount;
constexpr uint32_t kRawByte = 0x80000000;  // an invalid input byte: a starter that never composes

// one well-formed UTF-8 sequence at s[i]: its length, or 0 if s[i] does not start one.
// The second-byte ranges exclude overlongs, surrogates and > U+10FFFF, as CPython does.
size_t utf8_seq_len(const std::string & s, size_t i, size_t * n_valid = nullptr) {
    const auto b = (uint8_t) s[i];
    size_t need = 0;
    uint8_t lo = 0x80, hi = 0xBF;
    if (b < 0x80) {
        return 1;
    } else if (b >= 0xC2 && b <= 0xDF) {
        need = 1;
    } else if (b == 0xE0) {
        need = 2; lo = 0xA0;
    } else if ((b >= 0xE1 && b <= 0xEC) || b == 0xEE || b == 0xEF) {
        need = 2;
    } else if (b == 0xED) {
        need = 2; hi = 0x9F;
    } else if (b == 0xF0) {
        need = 3; lo = 0x90;
    } else if (b >= 0xF1 && b <= 0xF3) {
        need = 3;
    } else if (b == 0xF4) {
        need = 3; hi = 0x8F;
    }
    size_t k = 0;
    for (; need > 0 && k < need && i + 1 + k < s.size(); k++) {
        const auto c = (uint8_t) s[i + 1 + k];
        if (c < (k == 0 ? lo : 0x80) || c > (k == 0 ? hi : 0xBF)) {
            break;
        }
    }
    if (n_valid) {
        *n_valid = k;  // continuation bytes that fit before the sequence broke off
    }
    return need > 0 && k == need ? need + 1 : 0;
}

uint32_t utf8_cp(const std::string & s, size_t i, size_t len) {
    const auto b = (uint8_t) s[i];
    uint32_t cp = len == 1 ? b : len == 2 ? (b & 0x1F) : len == 3 ? (b & 0x0F) : (b & 0x07);
    for (size_t k = 1; k < len; k++) {
        cp = (cp << 6) | ((uint8_t) s[i + k] & 0x3F);
    }
    return cp;
}

void utf8_append(std::string & out, uint32_t cp) {
    if (cp < 0x80) {
        out += (char) cp;
    } else if (cp < 0x800) {
        out += (char) (0xC0 | (cp >> 6));
        out += (char) (0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += (char) (0xE0 | (cp >> 12));
        out += (char) (0x80 | ((cp >> 6) & 0x3F));
        out += (char) (0x80 | (cp & 0x3F));
    } else {
        out += (char) (0xF0 | (cp >> 18));
        out += (char) (0x80 | ((cp >> 12) & 0x3F));
        out += (char) (0x80 | ((cp >> 6) & 0x3F));
        out += (char) (0x80 | (cp & 0x3F));
    }
}

uint8_t nfc_class(uint32_t c) {
    const auto * it = std::upper_bound(std::begin(kNfcClass), std::end(kNfcClass), c,
                                       [](uint32_t v, const NfcClassRange & r) { return v < r.first; });
    return it != std::begin(kNfcClass) && c <= (it - 1)->last ? (it - 1)->ccc : 0;
}

void nfc_decompose(uint32_t c, std::vector<uint32_t> & out) {
    if (c >= kSBase && c < kSBase + kSCount) {
        const uint32_t s = c - kSBase;
        out.push_back(kLBase + s / kNCount);
        out.push_back(kVBase + s % kNCount / kTCount);
        if (s % kTCount) {
            out.push_back(kTBase + s % kTCount);
        }
        return;
    }
    const auto * d = std::lower_bound(std::begin(kNfcDecomp), std::end(kNfcDecomp), c,
                                      [](const NfcDecomp & e, uint32_t v) { return e.cp < v; });
    if (d == std::end(kNfcDecomp) || d->cp != c) {
        out.push_back(c);
        return;
    }
    nfc_decompose(d->first, out);
    if (d->second) {
        nfc_decompose(d->second, out);
    }
}

// the primary composite of (a, b), 0 if none
uint32_t nfc_compose(uint32_t a, uint32_t b) {
    if (a >= kLBase && a < kLBase + kLCount && b >= kVBase && b < kVBase + kVCount) {
        return kSBase + ((a - kLBase) * kVCount + (b - kVBase)) * kTCount;
    }
    if (a >= kSBase && a < kSBase + kSCount && (a - kSBase) % kTCount == 0 && b > kTBase && b < kTBase + kTCount) {
        return a + (b - kTBase);
    }
    static const std::vector<std::pair<uint64_t, uint32_t>> pairs = [] {
        std::vector<std::pair<uint64_t, uint32_t>> v;
        for (const NfcDecomp & d : kNfcDecomp) {
            if (d.composes) {
                v.push_back({(uint64_t) d.first << 32 | d.second, d.cp});
            }
        }
        std::sort(v.begin(), v.end());
        return v;
    }();
    const uint64_t key = (uint64_t) a << 32 | b;
    const auto it = std::lower_bound(pairs.begin(), pairs.end(), std::make_pair(key, uint32_t(0)));
    return it != pairs.end() && it->first == key ? it->second : 0;
}

}  // namespace

// exported (asr_text.h): the gateway's text code needs the same \s set
bool py_isspace(uint32_t c) {
    return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

namespace {

std::string replace_all(const std::string & s, const std::string & from) {
    std::string out;
    size_t i = 0;
    for (size_t j; (j = s.find(from, i)) != std::string::npos; i = j + from.size()) {
        out.append(s, i, j - i);
    }
    out.append(s, i, std::string::npos);
    return out;
}

// re.sub(r"<\|[^|]+\|>", "", s): a match is "<|", a non-empty run without '|', then "|>"
std::string drop_chatml_tokens(const std::string & s) {
    std::string out;
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '<' && i + 1 < s.size() && s[i + 1] == '|') {
            const size_t k = s.find('|', i + 2);
            if (k != std::string::npos && k > i + 2 && k + 1 < s.size() && s[k + 1] == '>') {
                i = k + 2;
                continue;
            }
        }
        out += s[i++];
    }
    return out;
}

std::string ascii_lower(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = (char) (c - 'A' + 'a');
        }
    }
    return s;
}

// VLLMASRClient._LANGUAGE_CODES and the matching entries of whisper's ISO639_1_SUPPORTED_LANGS.
// That table has no "yue": vLLM 0.32 sends "language yue" (with a warning), so the prompt keeps the code.
const struct { const char * name; const char * code; const char * prompt; } kLanguages[] = {
    {"chinese", "zh", "Chinese"},
    {"english", "en", "English"},
    {"japanese", "ja", "Japanese"},
    {"korean", "ko", "Korean"},
    {"cantonese", "yue", "yue"},
};

}  // namespace

std::string py_strip(const std::string & s) {
    size_t begin = std::string::npos, end = 0;
    for (size_t i = 0; i < s.size();) {
        const size_t len = utf8_seq_len(s, i);
        const bool space = len > 0 && py_isspace(utf8_cp(s, i, len));
        const size_t step = len > 0 ? len : 1;
        if (!space) {
            if (begin == std::string::npos) {
                begin = i;
            }
            end = i + step;
        }
        i += step;
    }
    return begin == std::string::npos ? std::string() : s.substr(begin, end - begin);
}

std::string utf8_fix(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        size_t n_valid = 0;
        const size_t len = utf8_seq_len(s, i, &n_valid);
        if (len > 0) {
            out.append(s, i, len);
            i += len;
        } else {
            out += kReplacement;
            i += 1 + n_valid;  // the broken prefix is one replacement; resume at the offending byte
        }
    }
    return out;
}

std::string utf8_stream_decode(const std::vector<std::string> & pieces) {
    std::string raw;
    size_t emit = 0;  // bytes emitted so far; always ends on a complete character
    for (const std::string & p : pieces) {
        raw += p;
        // after a complete character decoding restarts cleanly, so the new bytes alone decide
        const std::string tail = utf8_fix(raw.substr(emit));
        if (tail.size() < 3 || tail.compare(tail.size() - 3, 3, kReplacement) != 0) {
            emit = raw.size();
        }
    }
    raw.resize(emit);
    return utf8_fix(raw);
}

std::string utf8_nfc(const std::string & s) {
    // full canonical decomposition
    std::vector<uint32_t> cps;
    cps.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const size_t len = utf8_seq_len(s, i);
        if (len == 0) {
            cps.push_back(kRawByte | (uint8_t) s[i++]);
            continue;
        }
        nfc_decompose(utf8_cp(s, i, len), cps);
        i += len;
    }
    // canonical order: each run of marks sorted by class, equal classes keep their order
    for (size_t i = 0; i < cps.size(); i++) {
        size_t j = i;
        while (j < cps.size() && nfc_class(cps[j]) != 0) {
            j++;
        }
        std::stable_sort(cps.begin() + i, cps.begin() + j,
                         [](uint32_t x, uint32_t y) { return nfc_class(x) < nfc_class(y); });
        i = std::max(i, j);
    }
    // canonical composition: a mark joins the last starter unless a mark of the same or a higher
    // class (or a starter) stands between them; a starter joins only a starter right before it
    std::vector<uint32_t> out;
    out.reserve(cps.size());
    size_t starter = std::string::npos;
    uint8_t last = 0;
    for (const uint32_t c : cps) {
        const uint8_t k = nfc_class(c);
        if (starter != std::string::npos && (out.size() == starter + 1 || (last != 0 && last < k))) {
            if (const uint32_t comp = nfc_compose(out[starter], c)) {
                out[starter] = comp;
                continue;
            }
        }
        if (k == 0) {
            starter = out.size();
        }
        out.push_back(c);
        last = k;
    }
    std::string r;
    r.reserve(s.size());
    for (const uint32_t c : out) {
        if (c & kRawByte) {
            r += (char) (c & 0xFF);
        } else {
            utf8_append(r, c);
        }
    }
    return r;
}

std::string asr_context_from_hotwords(const std::vector<std::string> & terms) {
    std::string out;
    for (const std::string & t : terms) {
        const std::string term = py_strip(t);
        if (term.empty()) {
            continue;
        }
        out += out.empty() ? "专有名词：" : "、";
        out += term;
    }
    return out;
}

std::string asr_sanitize_context(const std::string & s) {
    std::string cur = s, prev;
    do {
        prev = cur;
        cur = replace_all(drop_chatml_tokens(cur), kAsrTextTag);
    } while (cur != prev);
    return cur;
}

std::string asr_language_code(const std::string & lang) {
    const std::string l = ascii_lower(py_strip(lang));
    for (const auto & e : kLanguages) {
        if (l == e.name) {
            return e.code;
        }
    }
    return l;
}

std::string asr_language_name(const std::string & lang) {
    const std::string code = asr_language_code(lang);
    for (const auto & e : kLanguages) {
        if (code == e.code) {
            return e.prompt;
        }
    }
    return code;
}

std::string asr_post_process(const std::string & raw) {
    const size_t p = raw.rfind(kAsrTextTag);
    return py_strip(p == std::string::npos ? raw : raw.substr(p + sizeof(kAsrTextTag) - 1));
}

}  // namespace eb
