// Settings::from_env: the port of src/echobridge/config.py Settings.from_env (config.py:271-433) for the
// keys the C++ server reads (phase 3 plan §4.1).  Owner: the "voices" module agent.
//
// The keys are read in config.py's argument order, so with several bad values the first error names
// the same key Py would name (the keys C++ ignores are skipped, as §4.1.3 wants).  The C++-only checks
// (LLM_URL, FAULT_INJECT, the empty LLM_API_KEY) come after them.

#include "config.h"

#include "asr_text.h"

#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>

namespace eb {

namespace {

constexpr const char * kPrefix = "ECHOBRIDGE_";

// Zero of every Unicode decimal-digit run (general category Nd, unicodedata 15.0 of the venv's Python
// 3.12; each run is the 10 digits zero..nine in order).  int() and float() accept any of them
// (_PyUnicode_TransformDecimalAndSpaceToASCII): a full-width "１８７８７" from a Chinese keyboard is a port.
constexpr uint32_t kNdZero[] = {
    0x30, 0x660, 0x6F0, 0x7C0, 0x966, 0x9E6, 0xA66, 0xAE6, 0xB66, 0xBE6, 0xC66, 0xCE6, 0xD66, 0xDE6,
    0xE50, 0xED0, 0xF20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80, 0x1A90, 0x1B50, 0x1BB0,
    0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0, 0xA9F0, 0xAA50, 0xABF0, 0xFF10, 0x104A0, 0x10D30,
    0x11066, 0x110F0, 0x11136, 0x111D0, 0x112F0, 0x11450, 0x114D0, 0x11650, 0x116C0, 0x11730, 0x118E0,
    0x11950, 0x11C50, 0x11D50, 0x11DA0, 0x11F50, 0x16A60, 0x16AC0, 0x16B50, 0x1D7CE, 0x1D7D8, 0x1D7E2,
    0x1D7EC, 0x1D7F6, 0x1E140, 0x1E2F0, 0x1E4F0, 0x1E950, 0x1FBF0,
};

int unicode_decimal(uint32_t cp) {
    for (uint32_t z : kNdZero) {
        if (cp >= z && cp < z + 10) {
            return (int) (cp - z);
        }
    }
    return -1;
}

// One code point from UTF-8 (strict: no overlongs, surrogates or values above U+10FFFF); false at the end
// or on a bad sequence.
bool next_cp(const std::string & s, size_t & i, uint32_t & cp) {
    if (i >= s.size()) {
        return false;
    }
    const unsigned char c = (unsigned char) s[i];
    int n;
    uint32_t min;
    if (c < 0x80) {
        cp = c;
        i++;
        return true;
    } else if ((c & 0xE0) == 0xC0) {
        n = 1; cp = c & 0x1F; min = 0x80;
    } else if ((c & 0xF0) == 0xE0) {
        n = 2; cp = c & 0x0F; min = 0x800;
    } else if ((c & 0xF8) == 0xF0) {
        n = 3; cp = c & 0x07; min = 0x10000;
    } else {
        return false;
    }
    if (i + n >= s.size()) {
        return false;
    }
    for (int k = 1; k <= n; k++) {
        const unsigned char cc = (unsigned char) s[i + k];
        if ((cc & 0xC0) != 0x80) {
            return false;
        }
        cp = (cp << 6) | (cc & 0x3F);
    }
    if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
        return false;
    }
    i += n + 1;
    return true;
}

// The first step of Python int()/float() on a str: every str.isspace character becomes ' ', every
// Unicode decimal digit its ASCII digit; any other non-ASCII character makes the number invalid.
// Then the ASCII whitespace around it goes (Py_ISSPACE: space \t \n \v \f \r).
bool to_ascii_number(const std::string & s, std::string & out) {
    out.clear();
    size_t i = 0;
    uint32_t cp = 0;
    while (i < s.size()) {
        if (!next_cp(s, i, cp)) {
            return false;
        }
        // CPython's _PyUnicode_TransformDecimalAndSpaceToASCII copies every code point below 127 as is,
        // so only the ASCII " \t\n\v\f\r" strip below; "7\x1c" is not a number although str.strip()
        // removes \x1c (selftest config port_24)
        if (cp < 127) {
            out += (char) cp;
        } else if (py_isspace(cp)) {
            out += ' ';
        } else {
            const int d = unicode_decimal(cp);
            if (d < 0) {
                return false;
            }
            out += (char) ('0' + d);
        }
    }
    auto ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'; };
    size_t b = 0, e = out.size();
    while (b < e && ws(out[b])) b++;
    while (e > b && ws(out[e - 1])) e--;
    out = out.substr(b, e - b);
    return true;
}

bool is_digit(char c) { return c >= '0' && c <= '9'; }

enum class IntParse { Ok, Bad, Range };

// CPython 3.12 int(str) refuses more than sys.int_info.default_max_str_digits digits with a ValueError
// (Objects/longobject.c long_from_non_binary_base), so config.py says "must be an integer": leading
// zeros count, '_', the sign and whitespace do not.  "0"*4300 + "7" is not a port in Py.
constexpr size_t kPyMaxStrDigits = 4300;

// int(raw) for base 10: sign, digits, '_' only between two digits (PyLong_FromString).
IntParse py_int(const std::string & raw, int & out) {
    std::string s;
    if (!to_ascii_number(raw, s)) {
        return IntParse::Bad;
    }
    size_t i = 0;
    bool neg = false;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) {
        neg = s[i] == '-';
        i++;
    }
    if (i >= s.size() || !is_digit(s[i])) {
        return IntParse::Bad;
    }
    long long v = 0;
    bool range = false;
    size_t digits = 0;
    for (; i < s.size(); i++) {
        if (s[i] == '_') {
            if (!is_digit(s[i - 1]) || i + 1 >= s.size() || !is_digit(s[i + 1])) {
                return IntParse::Bad;
            }
            continue;
        }
        if (!is_digit(s[i])) {
            return IntParse::Bad;
        }
        digits++;
        if (!range) {
            v = v * 10 + (s[i] - '0');
            if (v > (long long) INT_MAX + 1) {
                range = true;  // keep scanning: a bad character later is still Bad, as in Py
            }
        }
    }
    if (digits > kPyMaxStrDigits) {
        return IntParse::Bad;  // Py's ValueError, before any range question
    }
    if (neg) {
        v = -v;
    }
    if (range || v > INT_MAX || v < INT_MIN) {
        return IntParse::Range;
    }
    out = (int) v;
    return IntParse::Ok;
}

// float(raw): _Py_string_to_number_with_underscores ('_' only between two digits) then
// PyOS_string_to_double (sign; inf, infinity, nan in any case; digits [. digits] [e [sign] digits] with
// a digit in the mantissa; no hex).  The validated text goes to strtod, which rounds correctly as
// Python's dtoa does; an overflow gives +-inf, as float("1e400") does.
bool py_float(const std::string & raw, double & out) {
    std::string a;
    if (!to_ascii_number(raw, a)) {
        return false;
    }
    std::string s;
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i] == '_') {
            if (i == 0 || !is_digit(a[i - 1]) || i + 1 >= a.size() || !is_digit(a[i + 1])) {
                return false;
            }
            continue;
        }
        s += a[i];
    }
    size_t i = 0;
    bool neg = false;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) {
        neg = s[i] == '-';
        i++;
    }
    std::string word;
    for (size_t k = i; k < s.size(); k++) {
        word += (char) ((s[k] >= 'A' && s[k] <= 'Z') ? s[k] - 'A' + 'a' : s[k]);
    }
    if (word == "inf" || word == "infinity") {
        out = neg ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
        return true;
    }
    if (word == "nan") {
        out = neg ? -std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::quiet_NaN();
        return true;
    }
    size_t k = i;
    int mantissa_digits = 0;
    while (k < s.size() && is_digit(s[k])) { k++; mantissa_digits++; }
    if (k < s.size() && s[k] == '.') {
        k++;
        while (k < s.size() && is_digit(s[k])) { k++; mantissa_digits++; }
    }
    if (mantissa_digits == 0) {
        return false;
    }
    if (k < s.size() && (s[k] == 'e' || s[k] == 'E')) {
        k++;
        if (k < s.size() && (s[k] == '+' || s[k] == '-')) k++;
        int exp_digits = 0;
        while (k < s.size() && is_digit(s[k])) { k++; exp_digits++; }
        if (exp_digits == 0) {
            return false;
        }
    }
    if (k != s.size()) {
        return false;
    }
    out = strtod(s.c_str(), nullptr);
    return true;
}

std::string ascii_lower(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    }
    return s;
}

// The non-ASCII code points whose Python str.upper() is ASCII: all of them in unicodedata 15.0 (the
// venv's Python 3.12; scanned over every code point).  "warnıng".upper() is "WARNING" in Py.
constexpr struct {
    uint32_t cp;
    const char * upper;
} kUpperToAscii[] = {
    {0xDF, "SS"}, {0x131, "I"}, {0x17F, "S"}, {0xFB00, "FF"}, {0xFB01, "FI"},
    {0xFB02, "FL"}, {0xFB03, "FFI"}, {0xFB04, "FFL"}, {0xFB05, "ST"}, {0xFB06, "ST"},
};

// config.py:432 LOG_LEVEL .upper(), exact wherever the result can name a level: logging.py:10 looks the
// name up with getattr(logging, ...), and every such name is ASCII.  ASCII letters and kUpperToAscii are
// upper-cased; any other non-ASCII character stays as it is.  Py's upper case of such a character is
// non-ASCII too, so neither string names a level and both give INFO; only the stored text can differ.
std::string py_upper_level(const std::string & s) {
    std::string out;
    size_t i = 0;
    while (i < s.size()) {
        const size_t start = i;
        uint32_t cp = 0;
        if (!next_cp(s, i, cp)) {
            out += s[start];  // not UTF-8: Py holds a surrogate escape there, which is never a level name
            i = start + 1;
            continue;
        }
        const char * up = nullptr;
        for (const auto & m : kUpperToAscii) {
            if (m.cp == cp) {
                up = m.upper;
            }
        }
        if (cp >= 'a' && cp <= 'z') {
            out += (char) (cp - 'a' + 'A');
        } else if (up) {
            out += up;
        } else {
            out.append(s, start, i - start);
        }
    }
    return out;
}

struct Env {
    const EnvLookup & get;

    std::optional<std::string> raw(const char * key) const {
        const std::string name = std::string(kPrefix) + key;
        const char * v = get(name.c_str());
        if (!v) {
            return std::nullopt;
        }
        return std::string(v);
    }

    // "empty" in every config.py helper is raw.strip() == "" (config.py:15, 25, 32, 41, 57)
    std::optional<std::string> nonblank(const char * key) const {
        auto v = raw(key);
        if (!v || py_strip(*v).empty()) {
            return std::nullopt;
        }
        return v;
    }

    // config.py:13-20 _env_int; plus a C int range check (Py ints are unbounded)
    int integer(const char * key, int def) const {
        auto v = nonblank(key);
        if (!v) {
            return def;
        }
        int out = 0;
        switch (py_int(*v, out)) {
            case IntParse::Ok: return out;
            case IntParse::Range: throw ConfigError(std::string(kPrefix) + key + " is out of range");
            default: throw ConfigError(std::string(kPrefix) + key + " must be an integer");
        }
    }

    // config.py uses float(os.environ.get(KEY, "d")), which crashes on "" (CHG §4.1.1: empty = default)
    double number(const char * key, double def) const {
        auto v = nonblank(key);
        if (!v) {
            return def;
        }
        double out = 0;
        if (!py_float(*v, out)) {
            throw ConfigError(std::string(kPrefix) + key + " must be a number");
        }
        return out;
    }

    // config.py:23-27 _env_bool.  ASCII lower-casing is enough: no non-ASCII character lower-cases into
    // the letters of 1/true/yes/on (str.lower maps only U+212A KELVIN SIGN to ASCII, to 'k').
    bool boolean(const char * key, bool def) const {
        auto v = nonblank(key);
        if (!v) {
            return def;
        }
        const std::string s = ascii_lower(py_strip(*v));
        return s == "1" || s == "true" || s == "yes" || s == "on";
    }

    // config.py:30-35 _env_phrases
    std::vector<std::string> phrases(const char * key) const {
        std::vector<std::string> out;
        auto v = nonblank(key);
        if (!v) {
            return out;
        }
        size_t b = 0;
        for (;;) {
            const size_t e = v->find('|', b);
            const std::string part = py_strip(v->substr(b, e == std::string::npos ? std::string::npos : e - b));
            if (!part.empty()) {
                out.push_back(part);
            }
            if (e == std::string::npos) {
                break;
            }
            b = e + 1;
        }
        return out;
    }

    // config.py:38-52 _env_ints
    std::vector<int> ints(const char * key, const std::vector<int> & def) const {
        auto v = nonblank(key);
        if (!v) {
            return def;
        }
        std::vector<int> out;
        size_t b = 0;
        for (;;) {
            const size_t e = v->find(',', b);
            const std::string part = py_strip(v->substr(b, e == std::string::npos ? std::string::npos : e - b));
            if (!part.empty()) {
                int x = 0;
                if (py_int(part, x) != IntParse::Ok) {
                    throw ConfigError(std::string(kPrefix) + key + " must be a comma-separated integer list");
                }
                out.push_back(x);
            }
            if (e == std::string::npos) {
                break;
            }
            b = e + 1;
        }
        return out.empty() ? def : out;
    }

    // config.py:55-62 _env_choice (the message lists the choices sorted, as Py's sorted(choices))
    std::string choice(const char * key, const std::string & def, const std::vector<std::string> & sorted) const {
        auto v = nonblank(key);
        if (!v) {
            return def;
        }
        const std::string s = ascii_lower(py_strip(*v));
        for (const auto & c : sorted) {
            if (s == c) {
                return s;
            }
        }
        std::string list;
        for (const auto & c : sorted) {
            list += (list.empty() ? "'" : ", '") + c + "'";
        }
        throw ConfigError(std::string(kPrefix) + key + " must be one of [" + list + "]");
    }

    // os.environ.get(KEY, d).strip() [or d]: blank -> default (§0 Config)
    std::string stripped(const char * key, const std::string & def) const {
        auto v = nonblank(key);
        return v ? py_strip(*v) : def;
    }

    // os.environ.get(KEY, d) with no strip in config.py: kept verbatim; blank -> default (§0 Config)
    std::string verbatim(const char * key, const std::string & def) const {
        auto v = nonblank(key);
        return v ? *v : def;
    }
};

// httpx normalize_path (httpx 0.28.1 _urlparse.py:447-475, RFC 3986 5.2.4): "." and ".." segments go
// before the path is quoted; a ".." at the root stays at the root.  An encoded dot ("%2e") is an
// ordinary segment, as in httpx.
std::string drop_dot_segments(const std::string & path) {
    std::vector<std::string> segs;
    bool dots = false;
    for (size_t b = 0;;) {
        const size_t e = path.find('/', b);
        segs.push_back(path.substr(b, e == std::string::npos ? std::string::npos : e - b));
        dots = dots || segs.back() == "." || segs.back() == "..";
        if (e == std::string::npos) {
            break;
        }
        b = e + 1;
    }
    if (!dots) {
        return path;
    }
    std::vector<std::string> out;
    for (const auto & seg : segs) {
        if (seg == ".") {
            continue;
        }
        if (seg == "..") {
            if (!out.empty() && !(out.size() == 1 && out[0].empty())) {
                out.pop_back();
            }
            continue;
        }
        out.push_back(seg);
    }
    std::string joined;
    for (size_t k = 0; k < out.size(); k++) {
        joined += (k ? "/" : "") + out[k];
    }
    return joined;
}

// httpx quote() (_urlparse.py:478-525) with PATH_SAFE or QUERY_SAFE (:43-63): every byte of a non-ASCII
// character, and each ASCII character in `unsafe`, becomes %XX in upper-case hex of its UTF-8.  '%' is
// safe in both sets, so an existing escape, or a lone '%', stays as it is.  The caller has refused
// controls and space, and '#' / '?' cannot occur in what it passes.
std::string httpx_quote(const std::string & s, const char * unsafe) {
    static const char hex[] = "0123456789ABCDEF";
    std::string out;
    for (unsigned char c : s) {
        if (c >= 0x80 || (c != 0 && strchr(unsafe, c))) {
            out += '%';
            out += hex[c >> 4];
            out += hex[c & 15];
        } else {
            out += (char) c;
        }
    }
    return out;
}

// An http(s) URL split for httplib::Client(origin) + the request target.  false = not one (reason in
// why).  The target is httpx's URL.raw_path for the same string (what Py puts on the request line), so
// llm.cpp sends it as it is (set_path_encode(false)).  Stricter than httpx in what it refuses at startup
// (whitespace, control characters, invalid UTF-8, userinfo, a bad port, a non-ASCII host); Py accepts
// those and then fails or misroutes every request.
bool split_http_url(const std::string & url, std::string & origin, std::string & target, std::string & why) {
    for (unsigned char c : url) {
        if (c <= 0x20 || c == 0x7F) {
            why = "contains whitespace or a control character";
            return false;
        }
    }
    // os.environ holds invalid UTF-8 as surrogate escapes, which httpx's quote() cannot encode
    // (UnicodeEncodeError on every request)
    for (size_t i = 0; i < url.size();) {
        uint32_t cp = 0;
        if (!next_cp(url, i, cp)) {
            why = "is not valid UTF-8";
            return false;
        }
    }
    const size_t sep = url.find("://");
    if (sep == std::string::npos) {
        why = "must start with http:// or https://";
        return false;
    }
    const std::string scheme = ascii_lower(url.substr(0, sep));
    if (scheme != "http" && scheme != "https") {
        why = "must start with http:// or https://";
        return false;
    }
    const std::string rest = url.substr(sep + 3);
    const size_t auth_end = rest.find_first_of("/?#");
    const std::string authority = rest.substr(0, auth_end);
    std::string tail = auth_end == std::string::npos ? std::string() : rest.substr(auth_end);
    if (authority.find('@') != std::string::npos) {
        why = "must not carry user:password@";
        return false;
    }
    for (unsigned char c : authority) {
        if (c >= 0x80) {
            why = "host must be ASCII (IDNA is not supported)";
            return false;
        }
    }
    std::string host, port;
    if (!authority.empty() && authority[0] == '[') {
        const size_t close = authority.find(']');
        if (close == std::string::npos) {
            why = "has an unterminated [IPv6] host";
            return false;
        }
        host = authority.substr(0, close + 1);
        const std::string after = authority.substr(close + 1);
        if (!after.empty()) {
            if (after[0] != ':') {
                why = "has a bad host";
                return false;
            }
            port = after.substr(1);
        }
        if (host.size() <= 2) {
            why = "has no host";
            return false;
        }
    } else {
        const size_t colon = authority.find(':');
        host = authority.substr(0, colon);
        if (colon != std::string::npos) {
            port = authority.substr(colon + 1);
            if (port.find(':') != std::string::npos) {
                why = "has a bad host or port";
                return false;
            }
        }
        if (host.empty()) {
            why = "has no host";
            return false;
        }
    }
    host = ascii_lower(host);
    std::string port_out;
    if (!port.empty()) {
        long v = 0;
        for (char c : port) {
            if (!is_digit(c)) {
                why = "has a bad port";
                return false;
            }
            v = v * 10 + (c - '0');
            if (v > 65535) {
                break;
            }
        }
        if (v < 1 || v > 65535) {
            why = "has a port outside 1-65535";
            return false;
        }
        if (!((scheme == "http" && v == 80) || (scheme == "https" && v == 443))) {
            port_out = ":" + std::to_string(v);
        }
    }
    // the fragment never goes on the wire (httpx drops it too)
    const size_t hash = tail.find('#');
    if (hash != std::string::npos) {
        tail.resize(hash);
    }
    // httpx URL.raw_path (_urls.py:282-297): (path or "/") + ("?" + query when a '?' is present, even empty)
    const size_t q = tail.find('?');
    std::string path = httpx_quote(drop_dot_segments(tail.substr(0, q)), "\"<>`{}");
    if (path.empty()) {
        path = "/";
    }
    if (q != std::string::npos) {
        path += "?" + httpx_quote(tail.substr(q + 1), "\"<>");
    }
    origin = scheme + "://" + host + port_out;
    target = path;
    return true;
}

// llm_deepseek.py:54-59 _models_url, on the whole URL string as Py does it
std::string models_url(const std::string & url) {
    for (const char * suffix : {"/chat/completions", "/completions"}) {
        const size_t n = strlen(suffix);
        if (url.size() >= n && url.compare(url.size() - n, n, suffix) == 0) {
            return url.substr(0, url.size() - n) + "/models";
        }
    }
    std::string u = url;
    while (!u.empty() && u.back() == '/') {
        u.pop_back();
    }
    return u + "/models";
}

}  // namespace

Settings Settings::from_env(Mode mode, const EnvLookup & env) {
    const EnvLookup process_env = [](const char * name) -> const char * { return getenv(name); };
    const Env e{env ? env : process_env};
    Settings s;

    // config.py:273-280: DEV and TOKEN come first there, so their error wins over every other key
    s.dev = e.boolean("DEV", true);
    s.token = py_strip(e.raw("TOKEN").value_or(""));
    if (s.token.empty()) {
        if (!s.dev) {
            throw ConfigError("ECHOBRIDGE_TOKEN is required when ECHOBRIDGE_DEV is not enabled");
        }
        s.token = "dev-token";
    }
    // the rest in config.py:281-433 argument order
    s.bind = e.stripped("BIND", "127.0.0.1");
    s.port = e.integer("PORT", 18787);
    s.ws_ping_interval_s = e.integer("WS_PING_INTERVAL_S", s.ws_ping_interval_s);
    if (s.ws_ping_interval_s < 1) {
        throw ConfigError("ECHOBRIDGE_WS_PING_INTERVAL_S must be >= 1");
    }
    s.vad_endpoint_ms = e.integer("VAD_ENDPOINT_MS", 500);
    s.vad_min_speech_ms = e.integer("VAD_MIN_SPEECH_MS", 200);
    s.vad_max_speech_ms = e.integer("VAD_MAX_SPEECH_MS", 15000);
    s.vad_pre_roll_ms = e.integer("VAD_PRE_ROLL_MS", 800);
    s.vad_playback_pre_roll_ms = e.integer("VAD_PLAYBACK_PRE_ROLL_MS", 300);
    s.vad_long_pre_roll_ms = e.integer("VAD_LONG_PRE_ROLL_MS", 300);
    s.vad_long_pre_roll_after_ms = e.integer("VAD_LONG_PRE_ROLL_AFTER_MS", 2500);
    s.vad_tail_pad_ms = e.integer("VAD_TAIL_PAD_MS", 100);
    s.vad_speculative_lead_ms = e.integer("VAD_SPECULATIVE_LEAD_MS", 150);
    s.vad_speculative_long_lead_ms = e.integer("VAD_SPECULATIVE_LONG_LEAD_MS", 350);
    s.vad_speculative_long_after_ms = e.integer("VAD_SPECULATIVE_LONG_AFTER_MS", 2500);
    s.vad_start_ms = e.integer("VAD_START_MS", 64);
    s.silero_threshold = e.number("SILERO_THRESHOLD", 0.5);
    s.silero_start_threshold = e.number("SILERO_START_THRESHOLD", 0.35);
    s.vad_start_gap_windows = e.integer("VAD_START_GAP_WINDOWS", 1);
    s.vad_short_carry_ms = e.integer("VAD_SHORT_CARRY_MS", 1000);
    s.full_duplex = e.boolean("FULL_DUPLEX", false);
    // config.py:328: stripped with no default, so a set but empty value is "" (auto-detect, config.h)
    if (auto v = e.raw("ASR_LANGUAGE")) {
        s.asr_language = py_strip(*v);
    }
    s.asr_max_new_tokens = e.integer("ASR_MAX_NEW_TOKENS", 192);
    s.asr_hotwords = e.phrases("ASR_HOTWORDS");
    s.tts_failure_drain_s = e.number("TTS_FAILURE_DRAIN_S", 2.0);
    s.tts_max_new_tokens = e.integer("TTS_MAX_NEW_TOKENS", 512);
    s.tts_codec_chunk_ramp = e.ints("TTS_CODEC_CHUNK_RAMP", {2, 4, 8, 12, 25});
    s.tts_voice_id = e.stripped("TTS_VOICE_ID", "mingyue_v1");
    s.tts_voice_dir = e.stripped("TTS_VOICE_DIR", "~/.cache/echobridge/voices/mingyue");
    s.tts_voice_registry = e.stripped("TTS_VOICE_REGISTRY", "");
    s.tts_ref_audio = e.verbatim("TTS_REF_AUDIO", "~/.cache/echobridge/voices/mingyue/reference.wav");
    s.tts_ref_text = e.verbatim("TTS_REF_TEXT", "~/.cache/echobridge/voices/mingyue/reference.txt");
    s.llm_url = e.verbatim("LLM_URL", s.llm_url);
    s.llm_model = e.stripped("LLM_MODEL", "deepseek-v4.1-flash");
    s.llm_api_key = py_strip(e.raw("LLM_API_KEY").value_or(""));
    s.llm_max_tokens = e.integer("LLM_MAX_TOKENS", 400);
    s.llm_temperature = e.number("LLM_TEMPERATURE", 0.6);
    s.llm_first_token_timeout_s = e.number("LLM_FIRST_TOKEN_TIMEOUT_S", 8.0);
    s.llm_total_timeout_s = e.number("LLM_TOTAL_TIMEOUT_S", 30.0);
    s.llm_thinking = e.choice("LLM_THINKING", "disabled", {"disabled", "enabled"});
    s.llm_prewarm = e.boolean("LLM_PREWARM", true);
    // Phase 4 (D1): LLM_SPECULATIVE is no longer read here (silently ignored, like the §4.1.3 keys).
    // PREEMPT is C++ only; Env::boolean never throws, so its place does not change the error order.
    s.preempt = e.boolean("PREEMPT", true);
    s.tool_timeout_s = e.number("TOOL_TIMEOUT_S", 25.0);
    // config.py:432 upper-cases without a strip; blank is the default here (§0 Config)
    s.log_level = py_upper_level(e.verbatim("LOG_LEVEL", "INFO"));

    // C++-only keys (§4.1.2): the GGUF paths are new names, stripped like the other path keys
    s.tts_talker_gguf = expand_user(e.stripped("TTS_TALKER_GGUF", s.tts_talker_gguf));
    s.tts_mmproj_gguf = expand_user(e.stripped("TTS_MMPROJ_GGUF", s.tts_mmproj_gguf));
    s.asr_gguf = expand_user(e.stripped("ASR_GGUF", s.asr_gguf));
    s.asr_mmproj_gguf = expand_user(e.stripped("ASR_MMPROJ_GGUF", s.asr_mmproj_gguf));
    s.vad_gguf = expand_user(e.stripped("VAD_GGUF", s.vad_gguf));
    s.preempt_gguf = expand_user(e.stripped("PREEMPT_GGUF", s.preempt_gguf));

    // MemKernel config (defaults match configs/voice_k32.json; enforce parameter invariants)
    s.memkernel_embed_gguf = expand_user(e.stripped("MEMKERNEL_EMBED_GGUF", s.memkernel_embed_gguf));
    s.memkernel_rerank_gguf = expand_user(e.stripped("MEMKERNEL_RERANK_GGUF", s.memkernel_rerank_gguf));
    s.memkernel_store_path = expand_user(e.stripped("MEMKERNEL_STORE_PATH", s.memkernel_store_path));
    s.memkernel_ephemeral = e.boolean("MEMKERNEL_EPHEMERAL", false);
    s.memkernel_gpu = e.boolean("MEMKERNEL_GPU", true);
    s.memkernel_audit_path = expand_user(e.stripped("MEMKERNEL_AUDIT_PATH", s.memkernel_audit_path));
    s.memkernel_capacity_kb = e.integer("MEMKERNEL_CAPACITY_KB", s.memkernel_capacity_kb);
    s.memkernel_k_cand = e.integer("MEMKERNEL_K_CAND", s.memkernel_k_cand);
    s.memkernel_k_one_hop_reserve = e.integer("MEMKERNEL_K_ONE_HOP_RESERVE", s.memkernel_k_one_hop_reserve);
    s.memkernel_max_recalled_items = e.integer("MEMKERNEL_MAX_RECALLED_ITEMS", s.memkernel_max_recalled_items);
    s.memkernel_read_token_budget = e.integer("MEMKERNEL_READ_TOKEN_BUDGET", s.memkernel_read_token_budget);
    s.memkernel_save_interval_s = e.integer("MEMKERNEL_SAVE_INTERVAL_S", s.memkernel_save_interval_s);
    s.memkernel_idle_flush_s = e.integer("MEMKERNEL_IDLE_FLUSH_S", s.memkernel_idle_flush_s);
    if (s.memkernel_capacity_kb < 32) {
        throw ConfigError("ECHOBRIDGE_MEMKERNEL_CAPACITY_KB must be >= 32");
    }
    if (s.memkernel_k_cand < 1) {
        throw ConfigError("ECHOBRIDGE_MEMKERNEL_K_CAND must be >= 1");
    }
    if (s.memkernel_k_one_hop_reserve < 0 || s.memkernel_k_one_hop_reserve >= s.memkernel_k_cand) {
        throw ConfigError("ECHOBRIDGE_MEMKERNEL_K_ONE_HOP_RESERVE must satisfy 0 <= reserve < k_cand");
    }
    if (s.memkernel_max_recalled_items < 1 || s.memkernel_max_recalled_items > s.memkernel_k_cand) {
        throw ConfigError("ECHOBRIDGE_MEMKERNEL_MAX_RECALLED_ITEMS must satisfy 1 <= max_recalled_items <= k_cand");
    }
    if (s.memkernel_read_token_budget < 64) {
        throw ConfigError("ECHOBRIDGE_MEMKERNEL_READ_TOKEN_BUDGET must be >= 64");
    }
    if (s.memkernel_save_interval_s < 0) {
        throw ConfigError("ECHOBRIDGE_MEMKERNEL_SAVE_INTERVAL_S must be >= 0");
    }
    if (s.memkernel_idle_flush_s < 0) {
        throw ConfigError("ECHOBRIDGE_MEMKERNEL_IDLE_FLUSH_S must be >= 0");
    }

    // §4.1.1: a URL httplib cannot use exits now instead of failing every turn; the value is never
    // printed (a query string may carry a key)
    std::string why;
    if (!split_http_url(s.llm_url, s.llm_origin, s.llm_path, why)) {
        throw ConfigError("ECHOBRIDGE_LLM_URL " + why);
    }
    std::string models_origin;
    if (s.uses_opencode_go()) {
        s.llm_models_path = "/inference/go/v1/models";
    } else if (!split_http_url(models_url(s.llm_url), models_origin, s.llm_models_path, why)) {
        throw ConfigError("ECHOBRIDGE_LLM_URL gives no usable models URL: " + why);  // unreachable: only the path grows
    }

    // Q3 (§3.4): parsed like config.py _env_choice (choices in sorted order, as the error message lists
    // them).  preempt_reject: Phase 4 test #21 only (contract §5.4, F51).
    const std::string fault = e.choice("FAULT_INJECT", "", {"asr_echo", "asr_empty", "preempt_reject", "tts_fail"});
    s.fault_inject = fault == "tts_fail"       ? FaultInject::TtsFail
                   : fault == "asr_empty"      ? FaultInject::AsrEmpty
                   : fault == "asr_echo"       ? FaultInject::AsrEcho
                   : fault == "preempt_reject" ? FaultInject::PreemptReject
                                               : FaultInject::None;

    // CHG §4.1.1: Py fails later, at DeepSeekLLM() (llm_deepseek.py:31-32), and every WS then gets 1006
    if (mode == Mode::Server && s.llm_api_key.empty()) {
        throw ConfigError("ECHOBRIDGE_LLM_API_KEY is required: it is empty or unset");
    }

    set_log_level(parse_log_level(s.log_level));
    if (s.fault_inject != FaultInject::None) {
        EB_LOGW("config", "ECHOBRIDGE_FAULT_INJECT=%s: test-only fault injection is on", fault_inject_name(s.fault_inject));
    }
    if (s.memkernel_ephemeral) {
        EB_LOGW("config", "ECHOBRIDGE_MEMKERNEL_EPHEMERAL=1: test only, conversations are not remembered");
    }
    if (!s.memkernel_gpu) {
        EB_LOGW("config", "ECHOBRIDGE_MEMKERNEL_GPU=0: test only, the memory models run on the CPU");
    }
    return s;
}

}  // namespace eb
