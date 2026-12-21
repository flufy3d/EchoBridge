// Voice registry (port of src/echobridge/voices.py, frozen by test_http.py:449-568 and
// test_context.py:1005) and the per-voice codec codes (phase 3 plan §4.11).  Owner: the "voices" module.
//
// The registry is ported down to the stdlib calls voices.py makes, because test_http compares the
// registry outcome and paths decide it: pathlib's string normalization (Path(str) keeps ".." and
// symlinks, drops "" and "." parts), Path.resolve() = posixpath.realpath(strict=False) (resolves the
// symlinks that exist, takes the rest lexically, and raises on a symlink loop), Path.is_file() (False
// for ENOENT/ENOTDIR/EBADF/ELOOP or a NUL byte, raises for any other errno), read_text() (strict UTF-8,
// universal newlines) and json.loads (no BOM; NaN/Infinity and out-of-range numbers allowed).  An
// exception Python would let escape (PyError below) falls back to the single legacy voice exactly
// where load_voice_registry's `except Exception` does (voices.py:126-128).

#include "voices.h"

#include "asr_text.h"
#include "platform.h"

#include <openssl/evp.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

namespace eb {

namespace {

constexpr const char * kTag = "voices";

// A Python exception that voices.py does not catch where it is raised.  `os_error` = an OSError (the
// only kind _read_ref_text catches, voices.py:304); otherwise ValueError (a NUL byte reaching os.lstat
// or pwd.getpwnam) or RuntimeError (Path.resolve on a symlink loop).
struct PyError : std::runtime_error {
    bool os_error;
    PyError(const std::string & what, bool os) : std::runtime_error(what), os_error(os) {}
};

bool has_nul(const std::string & s) { return s.find('\0') != std::string::npos; }

// ---- posixpath (Python 3.12 posixpath.py) ----

#ifdef _WIN32
std::string norm_slashes(std::string s) {
    std::replace(s.begin(), s.end(), '\\', '/');
    return s;
}

bool is_win_drive_abs(const std::string & p) {
    return p.size() >= 2 && ((p[0] >= 'A' && p[0] <= 'Z') || (p[0] >= 'a' && p[0] <= 'z')) && p[1] == ':';
}
#endif

// join(a, b), posixpath.py:71-98 (plus Windows drive-letter & backslash handling under _WIN32)
std::string px_join(const std::string & a, const std::string & b) {
#ifdef _WIN32
    const std::string aa = norm_slashes(a);
    const std::string bb = norm_slashes(b);
    if (!bb.empty() && (bb[0] == '/' || is_win_drive_abs(bb))) {
        return bb;
    }
    if (aa.empty() || aa.back() == '/') {
        return aa + bb;
    }
    return aa + "/" + bb;
#else
    if (!b.empty() && b[0] == '/') {
        return b;
    }
    if (a.empty() || a.back() == '/') {
        return a + b;
    }
    return a + "/" + b;
#endif
}

// split(p), posixpath.py:100-110
void px_split(const std::string & p, std::string & head, std::string & tail) {
    const size_t slash = p.rfind('/');
    const size_t i = slash == std::string::npos ? 0 : slash + 1;
    head = p.substr(0, i);
    tail = p.substr(i);
    if (!head.empty() && head.find_first_not_of('/') != std::string::npos) {
        while (!head.empty() && head.back() == '/') {
            head.pop_back();
        }
    }
}

// splitroot(p), posixpath.py:138-164: "", "/" or exactly "//" (plus Windows drive root under _WIN32)
void px_splitroot(const std::string & p_in, std::string & root, std::string & rest) {
#ifdef _WIN32
    const std::string p = norm_slashes(p_in);
    if (is_win_drive_abs(p)) {
        const size_t n = (p.size() > 2 && p[2] == '/') ? 3 : 2;
        root = p.substr(0, n);
        rest = p.substr(n);
        return;
    }
#else
    const std::string & p = p_in;
#endif
    if (p.empty() || p[0] != '/') {
        root.clear();
        rest = p;
    } else if (p.size() < 2 || p[1] != '/' || (p.size() > 2 && p[2] == '/')) {
        root = "/";
        rest = p.substr(1);
    } else {
        root = "//";
        rest = p.substr(2);
    }
}

std::vector<std::string> split_slash(const std::string & s) {
    std::vector<std::string> out;
    size_t b = 0;
    for (;;) {
        const size_t e = s.find('/', b);
        out.push_back(s.substr(b, e == std::string::npos ? std::string::npos : e - b));
        if (e == std::string::npos) {
            return out;
        }
        b = e + 1;
    }
}

// normpath(p), posixpath.py:374-402
std::string px_normpath(const std::string & path) {
    if (path.empty()) {
        return ".";
    }
    std::string root, rest;
    px_splitroot(path, root, rest);
    std::vector<std::string> comps;
    for (const auto & c : split_slash(rest)) {
        if (c.empty() || c == ".") {
            continue;
        }
        if (c != ".." || (root.empty() && comps.empty()) || (!comps.empty() && comps.back() == "..")) {
            comps.push_back(c);
        } else if (!comps.empty()) {
            comps.pop_back();
        }
    }
    std::string out = root;
    for (size_t i = 0; i < comps.size(); i++) {
        out += (i ? "/" : "") + comps[i];
    }
    return out.empty() ? "." : out;
}

std::string getcwd_str() {
#ifdef _WIN32
    std::error_code ec;
    std::string cwd = std::filesystem::current_path(ec).generic_string();
    if (ec) {
        throw PyError(std::string("getcwd: ") + ec.message(), true);
    }
    return cwd;
#else
    std::vector<char> buf(4096);
    while (!getcwd(buf.data(), buf.size())) {
        if (errno != ERANGE) {
            throw PyError(std::string("getcwd: ") + strerror(errno), true);
        }
        buf.resize(buf.size() * 2);
    }
    return buf.data();
#endif
}

// abspath(p), posixpath.py:405-414
std::string px_abspath(const std::string & p) {
#ifdef _WIN32
    if (p.size() >= 2 && p[1] == ':') {
        std::string s = p;
        std::replace(s.begin(), s.end(), '\\', '/');
        return s;
    }
#endif
    if (p.empty() || p[0] != '/') {
        return px_normpath(px_join(getcwd_str(), p));
    }
    return px_normpath(p);
}

#ifdef _WIN32
std::string px_realpath(const std::string & p) {
    if (has_nul(p)) {
        throw PyError("embedded null byte", false);
    }
    std::string norm = p;
    std::replace(norm.begin(), norm.end(), '\\', '/');
    std::error_code ec;
    auto abs = std::filesystem::weakly_canonical(std::filesystem::path(norm), ec);
    if (!ec) {
        return abs.generic_string();
    }
    return px_abspath(norm);
}
#else
// _joinrealpath(path, rest, strict=False, seen), posixpath.py:429-485
std::pair<std::string, bool> joinrealpath(std::string path, std::string rest,
                                          std::map<std::string, std::optional<std::string>> & seen) {
    if (!rest.empty() && rest[0] == '/') {
        rest = rest.substr(1);
        path = "/";
    }
    while (!rest.empty()) {
        const size_t k = rest.find('/');
        const std::string name = rest.substr(0, k);
        rest = k == std::string::npos ? std::string() : rest.substr(k + 1);
        if (name.empty() || name == ".") {
            continue;
        }
        if (name == "..") {
            if (!path.empty()) {
                std::string head, tail;
                px_split(path, head, tail);
                path = head;
                if (tail == "..") {
                    path = px_join(px_join(path, ".."), "..");
                }
            } else {
                path = "..";
            }
            continue;
        }
        const std::string newpath = px_join(path, name);
        if (has_nul(newpath)) {
            throw PyError("embedded null byte", false);  // os.lstat raises ValueError, which realpath does not catch
        }
        struct stat st;
        const bool is_link = lstat(newpath.c_str(), &st) == 0 && S_ISLNK(st.st_mode);
        if (!is_link) {
            path = newpath;
            continue;
        }
        const auto it = seen.find(newpath);
        if (it != seen.end()) {
            if (it->second) {
                path = *it->second;
                continue;
            }
            return {px_join(newpath, rest), false};  // a loop: the rest stays unresolved
        }
        seen[newpath] = std::nullopt;
        std::vector<char> buf(4096);
        ssize_t n;
        while ((n = readlink(newpath.c_str(), buf.data(), buf.size())) == (ssize_t) buf.size()) {
            buf.resize(buf.size() * 2);
        }
        if (n < 0) {
            throw PyError(std::string("readlink: ") + strerror(errno), true);
        }
        auto r = joinrealpath(path, std::string(buf.data(), (size_t) n), seen);
        path = r.first;
        if (!r.second) {
            return {px_join(path, rest), false};
        }
        seen[newpath] = path;
    }
    return {path, true};
}

// realpath(p, strict=False), posixpath.py:420-425
std::string px_realpath(const std::string & p) {
    std::map<std::string, std::optional<std::string>> seen;
    return px_abspath(joinrealpath("", p, seen).first);
}
#endif

// ---- pathlib (Python 3.12 pathlib.py) ----

// str(Path(p)): _parse_path (pathlib.py:388-405) + _format_parsed_parts: the root kept as splitroot
// gives it, "" and "." parts dropped, ".." kept, "." for nothing
std::string pp_norm(const std::string & p) {
    if (p.empty()) {
        return ".";
    }
    std::string root, rest;
    px_splitroot(p, root, rest);
    std::string out = root;
    bool first = true;
    for (const auto & c : split_slash(rest)) {
        if (c.empty() || c == ".") {
            continue;
        }
        out += (first ? "" : "/") + c;
        first = false;
    }
    return out.empty() ? "." : out;
}

// str(Path(a) / b), pathlib.py:719 (with_segments -> posixpath.join of the two strings)
std::string pp_join(const std::string & a, const std::string & b) { return pp_norm(px_join(a, b)); }

// str(Path(p).parent), pathlib.py:732-739
std::string pp_parent(const std::string & p) {
    const std::string n = pp_norm(p);
    std::string root, rest;
    px_splitroot(n, root, rest);
    if (rest.empty() || n == ".") {
        return n;
    }
    const size_t slash = rest.rfind('/');
    const std::string out = root + (slash == std::string::npos ? std::string() : rest.substr(0, slash));
    return out.empty() ? "." : out;
}

// Path.resolve(strict=False), pathlib.py:1228-1250: realpath, then a stat that turns ELOOP into
// RuntimeError (realpath itself returns a loop unresolved)
std::string pp_resolve(const std::string & p) {
#ifdef _WIN32
    return px_realpath(p);
#else
    const std::string s = pp_norm(px_realpath(p));
    struct stat st;
    if (stat(s.c_str(), &st) != 0 && errno == ELOOP) {
        throw PyError("Symlink loop from " + s, false);
    }
    return s;
#endif
}

// Path.is_file(), pathlib.py:886-899 with _IGNORED_ERRNOS (pathlib.py:45)
bool pp_is_file(const std::string & p) {
    if (has_nul(p)) {
        return false;  // "Non-encodable path": os.stat raises ValueError, is_file returns False
    }
#ifdef _WIN32
    return platform_is_regular_file(p);
#else
    struct stat st;
    if (stat(p.c_str(), &st) == 0) {
        return S_ISREG(st.st_mode);
    }
    if (errno == ENOENT || errno == ENOTDIR || errno == EBADF || errno == ELOOP) {
        return false;
    }
    throw PyError(p + ": " + strerror(errno), true);
#endif
}

// os.path.expanduser: config.h expand_user, plus the ValueError pwd.getpwnam raises for a NUL in the
// user name (a JSON "\u0000" can put one there)
std::string py_expanduser(const std::string & p) {
    if (!p.empty() && p[0] == '~') {
        const size_t i = p.find('/', 1);
        if (i != 1 && has_nul(p.substr(1, i == std::string::npos ? std::string::npos : i - 1))) {
            throw PyError("embedded null character", false);
        }
    }
    return expand_user(p);
}

bool read_file(const std::string & path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    if (f.bad()) {
        return false;
    }
    out = ss.str();
    return true;
}

// Python's strict "utf-8" codec: no overlongs, surrogates, values above U+10FFFF or truncated sequences
bool utf8_valid(const std::string & s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char) s[i];
        int n;
        uint32_t cp, min;
        if (c < 0x80) {
            i++;
            continue;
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
    }
    return true;
}

// read_text()'s universal newlines: \r\n and a lone \r become \n
std::string universal_newlines(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\r') {
            out += '\n';
            if (i + 1 < s.size() && s[i + 1] == '\n') {
                i++;
            }
        } else {
            out += s[i];
        }
    }
    return out;
}

// json.loads accepts NaN, Infinity, -Infinity and numbers out of double range ("1e400" -> inf), which
// nlohmann rejects.  No registry rule looks at a number (every check is isinstance str/dict/list), so
// each such token outside strings becomes null and every number 0; a number is matched as the CPython
// scanner does (_json.c _match_number_unicode: -?(0|[1-9]\d*)(\.\d+)?([eE][-+]?\d+)?), so a text
// stays valid exactly when it was ("01" -> "00" and "1." -> "0." are still errors).
std::string py_json_numbers_to_null(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    auto digit = [&](size_t k) { return k < s.size() && s[k] >= '0' && s[k] <= '9'; };
    size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (c == '"') {
            const size_t start = i++;
            while (i < s.size() && s[i] != '"') {
                i += s[i] == '\\' ? 2 : 1;
            }
            i = std::min(i + 1, s.size());
            out.append(s, start, i - start);
            continue;
        }
        if (s.compare(i, 3, "NaN") == 0) {
            out += "null";
            i += 3;
            continue;
        }
        if (s.compare(i, 8, "Infinity") == 0) {
            out += "null";
            i += 8;
            continue;
        }
        if (s.compare(i, 9, "-Infinity") == 0) {
            out += "null";
            i += 9;
            continue;
        }
        if (c == '-' || digit(i)) {
            size_t j = i + (c == '-' ? 1 : 0);
            if (digit(j) && s[j] != '0') {
                while (digit(j)) j++;
            } else if (digit(j)) {
                j++;
            } else {
                out += c;  // a lone '-': not a number, the parser rejects it as Python does
                i++;
                continue;
            }
            if (j < s.size() && s[j] == '.' && digit(j + 1)) {
                j += 2;
                while (digit(j)) j++;
            }
            if (j < s.size() && (s[j] == 'e' || s[j] == 'E')) {
                size_t k = j + 1;
                if (k < s.size() && (s[k] == '+' || s[k] == '-')) k++;
                if (digit(k)) {
                    while (digit(k)) k++;
                    j = k;
                }
            }
            out += '0';
            i = j;
            continue;
        }
        out += c;
        i++;
    }
    return out;
}

// json.loads(path.read_text(encoding="utf-8")) for voices.py:133; nullopt where Py raises one of the
// errors _load_registry_file catches (OSError, ValueError incl. JSONDecodeError, UnicodeError), with why
std::optional<Json> read_registry_json(const std::string & path, std::string & why) {
    std::string bytes;
    if (!read_file(path, bytes)) {
        why = std::string("cannot read it: ") + strerror(errno);
        return std::nullopt;
    }
    if (!utf8_valid(bytes)) {
        why = "it is not UTF-8";
        return std::nullopt;
    }
    if (bytes.compare(0, 3, "\xEF\xBB\xBF") == 0) {
        why = "Unexpected UTF-8 BOM";  // json/__init__.py:335; nlohmann would skip the BOM
        return std::nullopt;
    }
    const std::string text = py_json_numbers_to_null(bytes);
    try {
        return Json::parse(text);
    } catch (const Json::parse_error & e) {
        // e.what() quotes the bytes last read ("last read: '...'"), i.e. file contents (voices.h: never in
        // the log).  Log only a line number, the form of Py's JSONDecodeError message: the number rewrite
        // above keeps every line break, so the line is the file's (its byte and column are not).  Line
        // breaks counted as read_text's universal newlines count them.
        size_t line = 1;
        const size_t end = std::min<size_t>(e.byte > 0 ? e.byte - 1 : 0, text.size());
        for (size_t k = 0; k < end; k++) {
            line += text[k] == '\n' || (text[k] == '\r' && (k + 1 >= text.size() || text[k + 1] != '\n'));
        }
        why = "JSON parse error on line " + std::to_string(line);
    } catch (const std::exception &) {
        why = "JSON error";  // not reached for a parse (sanitized numbers); kept free of contents anyway
    }
    return std::nullopt;
}

// ---- voices.py ----

// VOICE_ID_PATTERN ^[a-z0-9_]{4,80}$ (voices.py:27), applied after strip(), so the $-before-newline
// quirk of Python's re cannot apply
bool voice_id_ok(const std::string & id) {
    if (id.size() < 4 || id.size() > 80) {
        return false;
    }
    for (char c : id) {
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) {
            return false;
        }
    }
    return true;
}

// _resolve_path, voices.py:291-295
std::string resolve_path(const std::string & raw, const std::string & base) {
    const std::string expanded = py_expanduser(py_strip(raw));
#ifdef _WIN32
    const std::string norm = norm_slashes(expanded);
    if (!norm.empty() && (norm[0] == '/' || is_win_drive_abs(norm))) {
        return pp_norm(norm);  // absolute: normalized, never resolved
    }
    return pp_resolve(pp_join(base, pp_norm(norm)));
#else
    if (!expanded.empty() && expanded[0] == '/') {
        return pp_norm(expanded);  // absolute: normalized, never resolved
    }
    return pp_resolve(pp_join(base, pp_norm(expanded)));
#endif
}

// _read_ref_text, voices.py:298-306: "" for a missing file; OSError and UnicodeError give "" too
std::string read_ref_text(const std::string & path) {
    try {
        const std::string candidate = pp_norm(py_expanduser(path));
        if (!pp_is_file(candidate)) {
            return "";
        }
        std::string bytes;
        if (!read_file(candidate, bytes)) {
            EB_LOGW(kTag, "could not read voice reference text %s: %s", path.c_str(), strerror(errno));
            return "";
        }
        if (!utf8_valid(bytes)) {
            EB_LOGW(kTag, "could not read voice reference text %s: not UTF-8", path.c_str());
            return "";
        }
        return py_strip(universal_newlines(bytes));
    } catch (const PyError & e) {
        if (!e.os_error) {
            throw;
        }
        EB_LOGW(kTag, "could not read voice reference text %s: %s", path.c_str(), e.what());
        return "";
    }
}

const Json * member(const Json & obj, const char * key) {
    const auto it = obj.find(key);
    return it == obj.end() ? nullptr : &*it;
}

bool is_nonblank_string(const Json * j) { return j && j->is_string() && !py_strip(j->get<std::string>()).empty(); }

// _parse_voice, voices.py:175-221.  The log names the entry by index, not by its content.
std::optional<VoiceSpec> parse_voice(const Json & entry, const std::string & registry_file, size_t index) {
    if (!entry.is_object()) {
        EB_LOGW(kTag, "voice registry %s has a non-object entry (#%zu)", registry_file.c_str(), index);
        return std::nullopt;
    }
    const Json * raw_id = member(entry, "id");
    if (!raw_id || !raw_id->is_string() || !voice_id_ok(py_strip(raw_id->get<std::string>()))) {
        EB_LOGW(kTag, "voice registry %s has an invalid voice id (entry #%zu)", registry_file.c_str(), index);
        return std::nullopt;
    }
    VoiceSpec spec;
    spec.id = py_strip(raw_id->get<std::string>());
    const std::string base = pp_parent(registry_file);

    const Json * raw_audio = member(entry, "ref_audio");
    if (!is_nonblank_string(raw_audio)) {
        EB_LOGW(kTag, "voice %s has no ref_audio", spec.id.c_str());
        return std::nullopt;
    }
    spec.ref_audio = resolve_path(raw_audio->get<std::string>(), base);
    if (!pp_is_file(spec.ref_audio)) {
        EB_LOGW(kTag, "voice %s ref_audio is missing: %s", spec.id.c_str(), spec.ref_audio.c_str());
        return std::nullopt;
    }

    const Json * raw_text = member(entry, "ref_text");
    if (is_nonblank_string(raw_text)) {
        spec.ref_text = py_strip(raw_text->get<std::string>());
    } else {
        const Json * raw_text_file = member(entry, "ref_text_file");
        if (!is_nonblank_string(raw_text_file)) {
            EB_LOGW(kTag, "voice %s has no ref_text/ref_text_file", spec.id.c_str());
            return std::nullopt;
        }
        spec.ref_text = read_ref_text(resolve_path(raw_text_file->get<std::string>(), base));
        if (spec.ref_text.empty()) {
            EB_LOGW(kTag, "voice %s ref_text_file is empty or missing", spec.id.c_str());
            return std::nullopt;
        }
    }

    const Json * raw_name = member(entry, "name");
    spec.name = is_nonblank_string(raw_name) ? py_strip(raw_name->get<std::string>()) : spec.id;
    const Json * raw_description = member(entry, "description");
    spec.description = raw_description && raw_description->is_string() ? py_strip(raw_description->get<std::string>()) : "";
    return spec;
}

// _legacy_spec, voices.py:275-288 (the id is not checked against VOICE_ID_PATTERN, as in Py)
VoiceSpec legacy_spec(const Settings & s) {
    VoiceSpec spec;
    spec.id = py_strip(s.tts_voice_id.empty() ? std::string(kDefaultVoiceId) : s.tts_voice_id);
    if (spec.id.empty()) {
        spec.id = kDefaultVoiceId;
    }
    if (spec.id == kDefaultVoiceId) {
        spec.name = "月月";
        spec.description = "温暖自然，默认声线";
    } else {
        spec.name = spec.id;
        spec.description = "默认声线";
    }
    spec.ref_audio = resolve_path(s.tts_ref_audio, pp_norm(getcwd_str()));
    spec.ref_text = read_ref_text(s.tts_ref_text);
    spec.is_default = true;
    return spec;
}

// _single_default, voices.py:270-272
VoiceRegistry single_default(const Settings & s) {
    VoiceSpec spec = legacy_spec(s);
    const std::string id = spec.id;
    return VoiceRegistry({std::move(spec)}, id);
}

// _fallback_default, voices.py:224-241 (may append the legacy voice to specs)
std::string fallback_default(const Settings & s, std::vector<VoiceSpec> & specs) {
    VoiceSpec legacy = legacy_spec(s);
    for (const auto & v : specs) {
        if (v.id == legacy.id) {
            EB_LOGW(kTag, "voice registry default unavailable; using settings voice %s", legacy.id.c_str());
            return legacy.id;
        }
    }
    if (pp_is_file(legacy.ref_audio) && !legacy.ref_text.empty()) {
        EB_LOGW(kTag, "voice registry default unavailable; adding settings voice %s", legacy.id.c_str());
        specs.push_back(legacy);
        return legacy.id;
    }
    EB_LOGW(kTag, "voice registry default unavailable; using first usable voice %s", specs[0].id.c_str());
    return specs[0].id;
}

// _load_registry_file, voices.py:131-172; nullopt = unusable
std::optional<VoiceRegistry> load_registry_file(const std::string & path, const Settings & s) {
    std::string why;
    const std::optional<Json> payload = read_registry_json(path, why);
    if (!payload) {
        EB_LOGW(kTag, "voice registry %s is not readable JSON: %s", path.c_str(), why.c_str());
        return std::nullopt;
    }
    if (!payload->is_object()) {
        EB_LOGW(kTag, "voice registry %s must contain a JSON object", path.c_str());
        return std::nullopt;
    }
    const Json * entries = member(*payload, "voices");
    if (!entries || !entries->is_array() || entries->empty()) {
        EB_LOGW(kTag, "voice registry %s has no voices list", path.c_str());
        return std::nullopt;
    }
    std::vector<VoiceSpec> specs;
    for (size_t i = 0; i < entries->size(); i++) {
        std::optional<VoiceSpec> spec = parse_voice((*entries)[i], path, i);
        if (!spec) {
            continue;
        }
        bool dup = false;
        for (const auto & v : specs) {
            dup = dup || v.id == spec->id;
        }
        if (dup) {
            EB_LOGW(kTag, "voice registry %s has duplicate id %s; keeping first", path.c_str(), spec->id.c_str());
            continue;
        }
        specs.push_back(std::move(*spec));
    }
    if (specs.empty()) {
        EB_LOGW(kTag, "voice registry %s has no usable voices", path.c_str());
        return std::nullopt;
    }
    const Json * raw_default = member(*payload, "default");
    std::string default_id = is_nonblank_string(raw_default) ? raw_default->get<std::string>()
                           : (s.tts_voice_id.empty() ? std::string(kDefaultVoiceId) : s.tts_voice_id);
    default_id = py_strip(default_id);
    bool listed = false;
    for (const auto & v : specs) {
        listed = listed || v.id == default_id;
    }
    if (!listed) {
        default_id = fallback_default(s, specs);
    }
    return VoiceRegistry(std::move(specs), default_id);
}

struct ConfirmedVoice {
    int candidate;
    const char * id;
    const char * name;
    const char * description;
};

// CONFIRMED_VOICES, voices.py:32-36
constexpr ConfirmedVoice kConfirmedVoices[] = {
    {3, "mingyue_v1", "月月", "温暖自然，默认声线"},
    {1, "mingyue_xixi_v1", "汐汐", "明亮活泼，音调偏高"},
    {2, "mingyue_nuonuo_v1", "糯糯", "软糯温柔，音量偏轻"},
};

// _auto_registry, voices.py:244-267 (the short-circuits kept: is_file runs only after a ref_text, and
// stops at the first missing candidate, because is_file can raise)
VoiceRegistry auto_registry(const Settings & s) {
    const std::string voice_dir = pp_norm(py_expanduser(s.tts_voice_dir));
    std::string ref_text = read_ref_text(pp_join(voice_dir, "reference.txt"));
    if (ref_text.empty()) {
        ref_text = read_ref_text(s.tts_ref_text);
    }
    bool all = !ref_text.empty();
    for (size_t i = 0; all && i < 3; i++) {
        all = pp_is_file(pp_join(voice_dir, "candidate_" + std::to_string(kConfirmedVoices[i].candidate) + ".wav"));
    }
    if (!all) {
        return single_default(s);
    }
    std::vector<VoiceSpec> specs;
    for (const auto & c : kConfirmedVoices) {
        VoiceSpec v;
        v.id = c.id;
        v.name = c.name;
        v.description = c.description;
        v.ref_audio = pp_join(voice_dir, "candidate_" + std::to_string(c.candidate) + ".wav");
        v.ref_text = ref_text;
        specs.push_back(std::move(v));
    }
    EB_LOGI(kTag, "auto-registered %zu voices from %s", specs.size(), voice_dir.c_str());
    return VoiceRegistry(std::move(specs), kDefaultVoiceId);
}

// registry_path, voices.py:107-111
std::string registry_path(const Settings & s) {
    const std::string raw = py_strip(s.tts_voice_registry);
    if (!raw.empty()) {
        return pp_norm(py_expanduser(raw));
    }
    return pp_join(pp_norm(py_expanduser(s.tts_voice_dir)), "voices.json");
}

std::string lower_hex(const unsigned char * d, size_t n) {
    static const char * hex = "0123456789abcdef";
    std::string out(n * 2, '0');
    for (size_t i = 0; i < n; i++) {
        out[2 * i] = hex[d[i] >> 4];
        out[2 * i + 1] = hex[d[i] & 15];
    }
    return out;
}

// sha256 over the concatenation of parts (OpenSSL EVP; voices.cpp does not use text.h sha256_hex)
std::string sha256_parts(const std::vector<std::pair<const void *, size_t>> & parts) {
    EVP_MD_CTX * ctx = EVP_MD_CTX_new();
    unsigned char md[EVP_MAX_MD_SIZE];
    unsigned int n = 0;
    bool ok = ctx && EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1;
    for (const auto & p : parts) {
        ok = ok && EVP_DigestUpdate(ctx, p.first, p.second) == 1;
    }
    ok = ok && EVP_DigestFinal_ex(ctx, md, &n) == 1;
    EVP_MD_CTX_free(ctx);
    return ok ? lower_hex(md, n) : std::string();
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// mkdir -p
bool make_dirs(const std::string & dir) {
#ifdef _WIN32
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(dir), ec);
    return !ec && platform_is_dir(dir);
#else
    for (size_t pos = 1; pos <= dir.size(); pos++) {
        if (pos == dir.size() || dir[pos] == '/') {
            if (mkdir(dir.substr(0, pos).c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
        }
    }
    return platform_is_dir(dir);
#endif
}

// the stored hash may have been written in either case
std::string ascii_lower(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    }
    return s;
}

void note(VoiceCodes & r, const std::string & id, const std::string & msg) {
    EB_LOGW(kTag, "voice %s: %s", id.c_str(), msg.c_str());
    r.notes.push_back(msg);
}

int frames_of(const TtsVoice & v) {
    return v.n_codebooks > 0 ? (int) (v.ref_codes.size() / (size_t) v.n_codebooks) : 0;
}

}  // namespace

// ---- VoiceRegistry ----

VoiceRegistry VoiceRegistry::load(const Settings & s) {
    try {
        const std::string path = registry_path(s);
        if (pp_is_file(path)) {
            std::optional<VoiceRegistry> r = load_registry_file(path, s);
            if (r) {
                r->source_path_ = path;
                return std::move(*r);
            }
            EB_LOGW(kTag, "voice registry %s is unusable; using fallback voice", path.c_str());
        } else {
            EB_LOGI(kTag, "voice registry %s not found; using fallback voices", path.c_str());
        }
        return auto_registry(s);
    } catch (const std::exception & e) {
        EB_LOGE(kTag, "voice registry load failed; using fallback voice: %s", e.what());
    }
    try {
        return single_default(s);
    } catch (const std::exception & e) {
        // Py raises out of load_voice_registry here (the same _legacy_spec failed twice) and the gateway
        // does not start; load() never throws, so the legacy voice keeps its unresolved path
        EB_LOGE(kTag, "legacy voice: %s; keeping its path unresolved", e.what());
        VoiceSpec spec;
        spec.id = py_strip(s.tts_voice_id).empty() ? std::string(kDefaultVoiceId) : py_strip(s.tts_voice_id);
        spec.name = spec.id == kDefaultVoiceId ? "月月" : spec.id;
        spec.description = spec.id == kDefaultVoiceId ? "温暖自然，默认声线" : "默认声线";
        spec.ref_audio = expand_user(py_strip(s.tts_ref_audio));
        const std::string id = spec.id;
        return VoiceRegistry({std::move(spec)}, id);
    }
}

// voices.py:54-61 __post_init__
VoiceRegistry::VoiceRegistry(std::vector<VoiceSpec> voices, std::string default_id)
    : voices_(std::move(voices)), default_id_(std::move(default_id)) {
    if (voices_.empty()) {
        throw std::invalid_argument("voice registry must contain at least one voice");
    }
    bool listed = false;
    for (size_t i = 0; i < voices_.size(); i++) {
        for (size_t j = 0; j < i; j++) {
            if (voices_[j].id == voices_[i].id) {
                throw std::invalid_argument("voice registry contains duplicate ids");
            }
        }
        listed = listed || voices_[i].id == default_id_;
    }
    if (!listed) {
        throw std::invalid_argument("voice registry default_id is not registered");
    }
    for (auto & v : voices_) {
        v.is_default = v.id == default_id_;
    }
}

const VoiceSpec & VoiceRegistry::default_voice() const {
    const VoiceSpec * d = get(default_id_);
    static const VoiceSpec none;
    return d ? *d : none;
}

// voices.py:63-72 get
const VoiceSpec * VoiceRegistry::get(const std::string & id) const {
    const std::string target = py_strip(id);
    if (target.empty()) {
        return nullptr;
    }
    for (const auto & v : voices_) {
        if (v.id == target) {
            return &v;
        }
    }
    return nullptr;
}

// voices.py:74-89 resolve
VoiceRegistry::Resolved VoiceRegistry::resolve(const std::optional<std::string> & id) const {
    const VoiceSpec * spec = id ? get(*id) : nullptr;
    if (spec) {
        return {spec, false};
    }
    const VoiceSpec * def = get(default_id_);
    if (!id || py_strip(*id).empty()) {
        return {def, false};
    }
    return {def, true};
}

// voices.py:91-104 public
Json VoiceRegistry::public_json() const {
    Json list = Json::array();
    for (const auto & v : voices_) {
        list.push_back(Json{{"id", v.id}, {"name", v.name}, {"description", v.description}, {"default", v.id == default_id_}});
    }
    return Json{{"default", default_id_}, {"voices", list}};
}

// ---- codec codes (§4.11.2-3) ----

const char * voice_codes_source_name(VoiceCodesSource s) {
    switch (s) {
        case VoiceCodesSource::Stored: return "stored";
        case VoiceCodesSource::Cache: return "cache";
        case VoiceCodesSource::Encoded: return "encoded";
        default: return "failed";
    }
}

std::string voice_codes_cache_key(const std::string & wav_bytes, const std::string & ref_text,
                                  const std::string & mmproj_realpath, uint64_t mmproj_size, int64_t mmproj_mtime_ns) {
    static const char zero = '\0';
    const std::string size = std::to_string(mmproj_size);
    const std::string mtime = std::to_string(mmproj_mtime_ns);
    return sha256_parts({{wav_bytes.data(), wav_bytes.size()}, {&zero, 1},
                         {ref_text.data(), ref_text.size()}, {&zero, 1},
                         {mmproj_realpath.data(), mmproj_realpath.size()}, {&zero, 1},
                         {size.data(), size.size()}, {&zero, 1},
                         {mtime.data(), mtime.size()}});
}

std::string sha256_file_hex(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return "";
    }
    EVP_MD_CTX * ctx = EVP_MD_CTX_new();
    bool ok = ctx && EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1;
    std::vector<char> buf(1 << 16);
    while (ok && f) {
        f.read(buf.data(), (std::streamsize) buf.size());
        if (f.gcount() > 0) {
            ok = EVP_DigestUpdate(ctx, buf.data(), (size_t) f.gcount()) == 1;
        }
    }
    ok = ok && !f.bad();
    unsigned char md[EVP_MAX_MD_SIZE];
    unsigned int n = 0;
    ok = ok && EVP_DigestFinal_ex(ctx, md, &n) == 1;
    EVP_MD_CTX_free(ctx);
    return ok ? lower_hex(md, n) : std::string();
}

VoiceCodes voice_codes_for(Tts * tts, const VoiceSpec & spec, const VoiceCodesOptions & opt) {
    const auto t0 = std::chrono::steady_clock::now();
    VoiceCodes r;
    r.voice.id = spec.id;
    auto done = [&](VoiceCodesSource src, TtsVoice v) {
        v.id = spec.id;  // a cache entry keyed by content may come from another id with the same clip
        // The ICL transcript is always the registry's text, the one Py synthesizes with (tts.py:407-428,
        // tts_worker.py:152-156).  A stored file matches it only after strip (step 1), so the file's own
        // copy may carry padding that must not reach the prompt.
        v.ref_text = spec.ref_text;
        r.voice = std::move(v);
        r.source = src;
        r.ref_frames = frames_of(r.voice);
        r.ms = ms_since(t0);
        return r;
    };
    auto fail = [&](const std::string & why) {
        r.source = VoiceCodesSource::Failed;
        r.error = why;
        r.ms = ms_since(t0);
        return r;
    };

    std::string wav;
    if (!read_file(spec.ref_audio, wav)) {
        return fail("cannot read ref_audio " + spec.ref_audio + ": " + strerror(errno));
    }

    // 1. the stored file next to the WAV, only for the WAV it was exported from (§4.11.2 step 1)
    if (opt.use_stored) {
        const std::string stored = pp_join(pp_parent(spec.ref_audio), spec.id + ".voice.json");
        if (platform_is_regular_file(stored)) {
            std::string text;
            Json j;
            bool parsed = false;
            if (read_file(stored, text)) {
                try {
                    j = Json::parse(text);
                    parsed = j.is_object();
                } catch (const std::exception &) {
                }
            }
            const Json * sha = parsed ? member(j, "ref_audio_sha256") : nullptr;
            const Json * id = parsed ? member(j, "id") : nullptr;
            const Json * ref_text = parsed ? member(j, "ref_text") : nullptr;
            if (!parsed) {
                note(r, spec.id, "stored file " + stored + " is not a JSON object; ignored");
            } else if (!sha || !sha->is_string()) {
                note(r, spec.id, "stored file " + stored + " has no ref_audio_sha256; ignored "
                                 "(re-export it with qwen3tts_export_voice.py --ref-audio)");
            } else if (ascii_lower(sha->get<std::string>()) != sha256_parts({{wav.data(), wav.size()}})) {
                note(r, spec.id, "stored file " + stored + " was exported from another WAV (ref_audio_sha256 differs); ignored");
            } else if (!id || !id->is_string() || id->get<std::string>() != spec.id) {
                note(r, spec.id, "stored file " + stored + " belongs to another voice id; ignored");
            } else if (!ref_text || !ref_text->is_string() || py_strip(ref_text->get<std::string>()) != spec.ref_text) {
                note(r, spec.id, "stored file " + stored + " has another ref_text; ignored");
            } else {
                TtsVoice v;
                if (load_voice_file(stored, v) && frames_of(v) > 0 && !v.spk.empty()) {
                    return done(VoiceCodesSource::Stored, std::move(v));
                }
                note(r, spec.id, "stored file " + stored + " has no usable codes; ignored");
            }
        }
    }

    // 2. the cache keyed on the clip, its text and the mmproj (path, size, mtime) (§4.11.2 step 2)
    std::string cache_file;
    {
        const std::string mmproj = expand_user(opt.mmproj_path);
#ifdef _WIN32
        struct _stat64 st;
        std::error_code ec;
        std::string real_str = mmproj.empty() ? std::string() : std::filesystem::canonical(std::filesystem::path(mmproj), ec).generic_string();
        if (!real_str.empty() && !ec && _stat64(real_str.c_str(), &st) == 0) {
            const int64_t mtime_ns = (int64_t) st.st_mtime * 1000000000LL;
            cache_file = pp_join(expand_user(opt.cache_dir),
                                 voice_codes_cache_key(wav, spec.ref_text, real_str, (uint64_t) st.st_size, mtime_ns) + ".voice.json");
        } else if (opt.use_cache || opt.write_cache) {
            note(r, spec.id, "no cache: the mmproj " + (mmproj.empty() ? std::string("path is empty") : mmproj + " is missing"));
        }
#else
        char * real = mmproj.empty() ? nullptr : realpath(mmproj.c_str(), nullptr);
        struct stat st;
        if (real && stat(real, &st) == 0) {
            const int64_t mtime_ns = (int64_t) st.st_mtim.tv_sec * 1000000000LL + (int64_t) st.st_mtim.tv_nsec;
            cache_file = pp_join(expand_user(opt.cache_dir),
                                 voice_codes_cache_key(wav, spec.ref_text, real, (uint64_t) st.st_size, mtime_ns) + ".voice.json");
        } else if (opt.use_cache || opt.write_cache) {
            note(r, spec.id, "no cache: the mmproj " + (mmproj.empty() ? std::string("path is empty") : mmproj + " is missing"));
        }
        free(real);
#endif
    }
    r.cache_file = cache_file;
    if (opt.use_cache && !cache_file.empty()) {
        if (platform_file_exists(cache_file)) {
            TtsVoice v;
            if (load_voice_file(cache_file, v) && v.ref_text == spec.ref_text && frames_of(v) > 0 && !v.spk.empty()) {
                return done(VoiceCodesSource::Cache, std::move(v));
            }
            note(r, spec.id, "cache entry " + cache_file + " is unusable; encoding again");
        }
    }

    // 3. encode now, then cache (§4.11.2 step 3)
    if (!opt.allow_encode || !tts) {
        return fail(opt.allow_encode ? "no stored file or cache entry, and no TTS to encode with"
                                     : "no stored file or cache entry, and encoding is off");
    }
    TtsVoice v;
    if (!tts->encode_voice(spec.id, spec.ref_audio, spec.ref_text, v)) {
        return fail("Tts::encode_voice failed for " + spec.ref_audio);
    }
    if (opt.write_cache && !cache_file.empty()) {
        // write then rename: a reader never sees half a file, and two writers of one key agree anyway
        const std::string dir = pp_parent(cache_file);
        const std::string tmp = cache_file + ".tmp." + std::to_string(current_pid());
        if (!make_dirs(dir) || !save_voice_file(tmp, v) || !platform_replace_file(tmp, cache_file)) {
            platform_unlink(tmp);
            note(r, spec.id, "could not write the cache entry " + cache_file);
        } else {
            EB_LOGI(kTag, "voice %s: encoded %d reference frames, cached as %s", spec.id.c_str(), frames_of(v),
                    cache_file.c_str());
        }
    }
    return done(VoiceCodesSource::Encoded, std::move(v));
}

bool voice_fits(const TtsVoice & voice, const TtsParams & params, std::string * why) {
    auto say = [&](const std::string & s) {
        if (why) {
            *why = s;
        }
    };
    if (voice.n_codebooks <= 0 || voice.ref_codes.empty() || voice.ref_codes.size() % (size_t) voice.n_codebooks != 0) {
        say("malformed reference codes (" + std::to_string(voice.ref_codes.size()) + " codes, n_codebooks " +
            std::to_string(voice.n_codebooks) + ")");
        return false;
    }
    if (voice.spk.empty()) {
        say("no speaker embedding");
        return false;
    }
    const long long ref_frames = (long long) (voice.ref_codes.size() / (size_t) voice.n_codebooks);
    // mtmd-helper-gen.cpp:242-306: role 3, codec prefix 3 ("auto") or 4 (a language), speaker 1, codec_pad 1
    const long long prefix = (params.lang.empty() || params.lang == "auto") ? 3 : 4;
    const bool icl = !voice.ref_text.empty();
    // :308-346: ICL adds codec_bos + one row per reference frame; without ICL only the first text token
    const long long rows = 3 + prefix + 1 + 1 + (icl ? 1 + ref_frames : 1);
    const long long frames = std::min(params.max_frames, params.n_ctx - 128);  // tts.cpp:301
    const bool ok = rows + frames <= params.n_ctx;
    say("prompt " + std::to_string(rows) + " rows (" + std::to_string(ref_frames) + " reference frames) + " +
        std::to_string(frames) + " frames " + (ok ? "<=" : ">") + " n_ctx " + std::to_string(params.n_ctx));
    return ok;
}

}  // namespace eb
