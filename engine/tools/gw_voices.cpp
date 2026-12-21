// The voices module's part of echobridge-gateway-tool (gateway_tool.h): the selftest groups that
// scripts/gateway_voices_cases.py writes from the real config.py / voices.py / llm_deepseek.py
// (registry, resolve, config, voice_cache_key, llm_url_split) and --voices-check registry|config|codes
// (var/bench/phase9/phase3_interfaces.md §6.3, §8.3).  Owner: the "voices" module agent.

#include "gateway_tool.h"

#include "config.h"
#include "tts.h"
#include "voices.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "platform.h"

namespace eb {
namespace gwtool {

namespace {

// JSON for a double as the generator writes it: a number, or "nan"/"inf"/"-inf" (JSON has neither)
Json num(double d) {
    if (std::isnan(d)) {
        return "nan";
    }
    if (std::isinf(d)) {
        return d > 0 ? "inf" : "-inf";
    }
    return d;
}

// Every Settings field under its C++ name.  mask: the token and the LLM key become "<set>"/"<empty>"
// (--voices-check config, §8.3); the selftest compares them unmasked but never prints them.
Json settings_json(const Settings & s, bool mask) {
    auto secret = [&](const std::string & v) -> Json { return mask ? Json(v.empty() ? "<empty>" : "<set>") : Json(v); };
    Json j;
    j["bind"] = s.bind;
    j["port"] = s.port;
    j["dev"] = s.dev;
    j["token"] = secret(s.token);
    j["log_level"] = s.log_level;
    j["log_level_value"] = (int) parse_log_level(s.log_level);  // the filter from_env set (Py logging numbers)
    j["vad_endpoint_ms"] = s.vad_endpoint_ms;
    j["vad_min_speech_ms"] = s.vad_min_speech_ms;
    j["vad_max_speech_ms"] = s.vad_max_speech_ms;
    j["vad_pre_roll_ms"] = s.vad_pre_roll_ms;
    j["vad_playback_pre_roll_ms"] = s.vad_playback_pre_roll_ms;
    j["vad_long_pre_roll_ms"] = s.vad_long_pre_roll_ms;
    j["vad_long_pre_roll_after_ms"] = s.vad_long_pre_roll_after_ms;
    j["vad_tail_pad_ms"] = s.vad_tail_pad_ms;
    j["vad_speculative_lead_ms"] = s.vad_speculative_lead_ms;
    j["vad_speculative_long_lead_ms"] = s.vad_speculative_long_lead_ms;
    j["vad_speculative_long_after_ms"] = s.vad_speculative_long_after_ms;
    j["vad_start_ms"] = s.vad_start_ms;
    j["vad_start_gap_windows"] = s.vad_start_gap_windows;
    j["vad_short_carry_ms"] = s.vad_short_carry_ms;
    j["silero_threshold"] = num(s.silero_threshold);
    j["silero_start_threshold"] = num(s.silero_start_threshold);
    j["full_duplex"] = s.full_duplex;
    j["asr_language"] = s.asr_language;
    j["asr_max_new_tokens"] = s.asr_max_new_tokens;
    j["asr_hotwords"] = s.asr_hotwords;
    j["asr_context"] = s.asr_context();
    j["tts_voice_id"] = s.tts_voice_id;
    j["tts_voice_dir"] = s.tts_voice_dir;
    j["tts_voice_registry"] = s.tts_voice_registry;
    j["tts_ref_audio"] = s.tts_ref_audio;
    j["tts_ref_text"] = s.tts_ref_text;
    j["tts_codec_chunk_ramp"] = s.tts_codec_chunk_ramp;
    j["tts_max_new_tokens"] = s.tts_max_new_tokens;
    j["tts_failure_drain_s"] = num(s.tts_failure_drain_s);
    j["llm_url"] = s.llm_url;
    j["llm_model"] = s.llm_model;
    j["llm_api_key"] = secret(s.llm_api_key);
    j["llm_max_tokens"] = s.llm_max_tokens;
    j["llm_temperature"] = num(s.llm_temperature);
    j["llm_thinking"] = s.llm_thinking;
    j["llm_first_token_timeout_s"] = num(s.llm_first_token_timeout_s);
    j["llm_total_timeout_s"] = num(s.llm_total_timeout_s);
    j["llm_prewarm"] = s.llm_prewarm;
    j["preempt"] = s.preempt;
    j["tool_timeout_s"] = num(s.tool_timeout_s);
    j["llm_origin"] = s.llm_origin;
    j["llm_path"] = s.llm_path;
    j["llm_models_path"] = s.llm_models_path;
    j["tts_talker_gguf"] = s.tts_talker_gguf;
    j["tts_mmproj_gguf"] = s.tts_mmproj_gguf;
    j["asr_gguf"] = s.asr_gguf;
    j["asr_mmproj_gguf"] = s.asr_mmproj_gguf;
    j["vad_gguf"] = s.vad_gguf;
    j["preempt_gguf"] = s.preempt_gguf;
    j["fault_inject"] = fault_inject_name(s.fault_inject);
    return j;
}

// a JSON env map -> EnvLookup (the strings live as long as the lookup)
EnvLookup map_env(const Json & env) {
    auto m = std::make_shared<std::map<std::string, std::string>>();
    if (env.is_object()) {
        for (const auto & [k, v] : env.items()) {
            (*m)[k] = v.get<std::string>();
        }
    }
    return [m](const char * name) -> const char * {
        const auto it = m->find(name);
        return it == m->end() ? nullptr : it->second.c_str();
    };
}

// A case's process state: HOME and the working directory (both decide paths in voices.py), and the
// log threshold (from_env sets it).  Restored when the case ends.
struct CaseScope {
    bool had_home = false;
    std::string home;
    std::string cwd;
    int log_level = 0;

    explicit CaseScope(const Json & c) {
        const char * h = getenv("HOME");
        had_home = h != nullptr;
        home = h ? h : "";
        char buf[8192];
        cwd = getcwd(buf, sizeof buf) ? buf : "";
        log_level = log_threshold().load();
        if (c.contains("home") && c["home"].is_string()) {
            eb::set_env_var("HOME", c["home"].get<std::string>().c_str(), true);
        }
        if (c.contains("cwd") && c["cwd"].is_string() && chdir(c["cwd"].get<std::string>().c_str()) != 0) {
            throw std::runtime_error("cannot chdir to " + c["cwd"].get<std::string>());
        }
    }
    ~CaseScope() {
        if (had_home) {
            eb::set_env_var("HOME", home.c_str(), true);
        } else {
            eb::unset_env_var("HOME");
        }
        if (!cwd.empty() && chdir(cwd.c_str()) != 0) {
            fprintf(stderr, "selftest: cannot return to %s\n", cwd.c_str());
        }
        log_threshold().store(log_level);
    }
};

using CaseFn = bool (*)(const Json & c, Json & got, Json & want_shown);

GroupResult run_group(const Json & cases, CaseFn fn) {
    GroupResult r;
    r.claimed = true;
    for (const auto & c : cases) {
        r.cases++;
        Json got, want;
        bool ok = false;
        try {
            ok = fn(c, got, want);
        } catch (const std::exception & e) {
            got = Json{{"exception", e.what()}};
        }
        if (!ok) {
            r.mismatches++;
            if (r.failures.size() < 20) {
                r.failures.push_back(Json{{"id", c.value("id", "?")}, {"want", want.is_null() ? c.value("want", Json()) : want}, {"got", got}});
            }
        }
    }
    return r;
}

Json registry_got(const VoiceRegistry & reg) {
    Json voices = Json::array();
    for (const auto & v : reg.voices()) {
        voices.push_back(Json{{"id", v.id}, {"name", v.name}, {"description", v.description},
                              {"ref_audio", v.ref_audio}, {"ref_text", v.ref_text}, {"default", v.is_default}});
    }
    return Json{{"public", reg.public_json()}, {"public_dump", reg.public_json().dump()},
                {"default", reg.default_id()}, {"voices", voices}};
}

// registry: the public list (order-sensitive JSON and its exact bytes), the default, and per voice the
// resolved ref_audio path and ref_text (voice_codes_for depends on both)
bool registry_case(const Json & c, Json & got, Json & want) {
    CaseScope scope(c);
    const Settings s = Settings::from_env(Settings::Mode::Tool, map_env(c.at("env")));
    got = registry_got(VoiceRegistry::load(s));
    const Json & w = c.at("want");
    return got["public"] == w.at("public") && got["public_dump"] == w.at("public_dump") &&
           got["default"] == w.at("default") && got["voices"] == w.at("voices");
}

bool resolve_case(const Json & c, Json & got, Json & want) {
    CaseScope scope(c);
    const Settings s = Settings::from_env(Settings::Mode::Tool, map_env(c.at("env")));
    const VoiceRegistry reg = VoiceRegistry::load(s);
    const Json & in = c.at("in");
    const auto res = reg.resolve(in.is_null() ? std::nullopt : std::optional<std::string>(in.get<std::string>()));
    got = Json{{"id", res.spec ? Json(res.spec->id) : Json()}, {"name", res.spec ? Json(res.spec->name) : Json()},
               {"fallback", res.fallback}};
    return got == c.at("want");
}

// config: env map -> the listed fields, or a ConfigError naming the key Py names first
bool config_case(const Json & c, Json & got, Json & want) {
    CaseScope scope(c);
    const auto mode = c.value("mode", "tool") == "server" ? Settings::Mode::Server : Settings::Mode::Tool;
    const Json & w = c.at("want");
    Json fields;
    try {
        fields = settings_json(Settings::from_env(mode, map_env(c.at("env"))), false);
    } catch (const ConfigError & e) {
        got = Json{{"error", true}, {"message", e.what()}};
        // every ConfigError starts with "<KEY> " (config.cpp), so one key cannot match inside another's name
        return w.at("error").get<bool>() && std::string(e.what()).rfind(w.at("key").get<std::string>() + " ", 0) == 0;
    }
    if (w.at("error").get<bool>()) {
        got = Json{{"error", false}};
        return false;
    }
    bool ok = true;
    Json diff_got, diff_want;
    for (const auto & [k, v] : w.at("fields").items()) {
        const Json g = fields.contains(k) ? fields[k] : Json("<no such field>");
        if (g != v) {
            ok = false;
            const bool secret = k == "token" || k == "llm_api_key";  // never printed, even fake ones
            diff_got[k] = secret ? Json("<differs>") : g;
            diff_want[k] = secret ? Json("<hidden>") : v;
        }
    }
    got = Json{{"error", false}, {"fields", diff_got}};
    want = Json{{"error", false}, {"fields", diff_want}};
    return ok;
}

bool hex_decode(const std::string & h, std::string & out) {
    auto val = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; };
    if (h.size() % 2) {
        return false;
    }
    out.clear();
    for (size_t i = 0; i < h.size(); i += 2) {
        const int a = val(h[i]), b = val(h[i + 1]);
        if (a < 0 || b < 0) {
            return false;
        }
        out += (char) (a * 16 + b);
    }
    return true;
}

bool cache_key_case(const Json & c, Json & got, Json & want) {
    std::string wav;
    if (!hex_decode(c.at("wav_hex").get<std::string>(), wav)) {
        got = "bad wav_hex";
        return false;
    }
    got = voice_codes_cache_key(wav, c.at("ref_text").get<std::string>(), c.at("mmproj_realpath").get<std::string>(),
                                c.at("size").get<uint64_t>(), c.at("mtime_ns").get<int64_t>());
    return got == c.at("want");
}

bool url_case(const Json & c, Json & got, Json & want) {
    CaseScope scope(c);
    // url_hex: bytes JSON cannot carry (invalid UTF-8), handed to from_env as they are
    std::optional<std::string> url;
    if (c.contains("url_hex")) {
        std::string bytes;
        if (!hex_decode(c.at("url_hex").get<std::string>(), bytes)) {
            got = "bad url_hex";
            return false;
        }
        url = bytes;
    } else if (!c.at("url").is_null()) {
        url = c.at("url").get<std::string>();
    }
    const EnvLookup lookup = [url](const char * name) -> const char * {
        return url && strcmp(name, "ECHOBRIDGE_LLM_URL") == 0 ? url->c_str() : nullptr;
    };
    try {
        const Settings s = Settings::from_env(Settings::Mode::Tool, lookup);
        got = Json{{"valid", true}, {"origin", s.llm_origin}, {"path", s.llm_path}, {"models_path", s.llm_models_path}};
    } catch (const ConfigError & e) {
        got = Json{{"valid", false}, {"message", e.what()}};
        return !c.at("want").at("valid").get<bool>();
    }
    return got == c.at("want");
}

// ---- --voices-check ----

void usage() {
    fprintf(stderr,
        "usage: echobridge-gateway-tool --voices-check MODE [options]   (configuration from the ECHOBRIDGE_* environment)\n"
        "  registry   VoiceRegistry::load: public_json, default, source_path, per voice id/ref_audio/ref_text length\n"
        "  config     Settings::from_env(Tool) as JSON; token and LLM key only as <set>/<empty>\n"
        "  codes      voice_codes_for + voice_fits for every voice; options:\n"
        "     --encode            load the TTS GGUFs (GPU; run under flock $HOME/work/p3/gpu.lock) and encode\n"
        "                         what is neither stored nor cached, then Tts::add_voice each voice that fits\n"
        "     --cache-dir DIR     voice-codes cache (default ~/.cache/echobridge/voice-codes)\n"
        "     --no-cache-write    do not write encoded codes to the cache\n"
        "     --no-stored         skip step 1 (stored <id>.voice.json)\n"
        "     --no-cache          skip reading step 2 (cache)\n"
        "     --expect ID=SOURCE  require voice ID to come from SOURCE (stored|cache|encoded|failed); repeatable.\n"
        "                         Exit 0 iff every expectation holds and every non-failed voice fits; without\n"
        "                         --expect, iff the default voice has codes that fit.  Either way every\n"
        "                         non-failed voice must carry the registry's ref_text.\n");
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void print(const Json & j) {
    printf("%s\n", j.dump(2, ' ', false, Json::error_handler_t::replace).c_str());
    fflush(stdout);
}

int check_registry() {
    const Settings s = Settings::from_env(Settings::Mode::Tool);
    const auto t0 = std::chrono::steady_clock::now();
    const VoiceRegistry reg = VoiceRegistry::load(s);
    const double ms = ms_since(t0);
    Json voices = Json::array();
    for (const auto & v : reg.voices()) {
        size_t chars = 0;
        for (unsigned char c : v.ref_text) {
            chars += (c & 0xC0) != 0x80;  // code points, not bytes (interfaces §3)
        }
        voices.push_back(Json{{"id", v.id}, {"ref_audio", v.ref_audio},
                              {"ref_audio_exists", eb::platform_is_regular_file(v.ref_audio)},
                              {"ref_text_chars", chars}, {"default", v.is_default}});
    }
    print(Json{{"mode", "registry"}, {"load_ms", ms}, {"source_path", reg.source_path()}, {"default", reg.default_id()},
               {"public", reg.public_json()}, {"voices", voices}});
    return reg.voices().empty() ? 1 : 0;
}

int check_config() {
    const Settings s = Settings::from_env(Settings::Mode::Tool);
    print(Json{{"mode", "config"}, {"settings", settings_json(s, true)}});
    return 0;
}

int check_codes(int argc, char ** argv) {
    bool encode = false;
    VoiceCodesOptions opt;
    std::vector<std::pair<std::string, std::string>> expect;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--encode") {
            encode = true;
        } else if (a == "--cache-dir" && i + 1 < argc) {
            opt.cache_dir = argv[++i];
        } else if (a == "--no-cache-write") {
            opt.write_cache = false;
        } else if (a == "--no-stored") {
            opt.use_stored = false;
        } else if (a == "--no-cache") {
            opt.use_cache = false;
        } else if (a == "--expect" && i + 1 < argc) {
            const std::string e = argv[++i];
            const size_t eq = e.find('=');
            if (eq == std::string::npos) {
                usage();
                return 2;
            }
            expect.emplace_back(e.substr(0, eq), e.substr(eq + 1));
        } else {
            usage();
            return 2;
        }
    }
    const Settings s = Settings::from_env(Settings::Mode::Tool);
    const VoiceRegistry reg = VoiceRegistry::load(s);
    opt.mmproj_path = s.tts_mmproj_gguf;
    opt.allow_encode = encode;

    TtsParams params;
    params.talker_path = s.tts_talker_gguf;
    params.mmproj_path = s.tts_mmproj_gguf;
    params.max_frames = s.tts_max_new_tokens;
    params.ramp = s.tts_codec_chunk_ramp;

    std::unique_ptr<Tts> tts;
    double load_ms = 0;
    if (encode) {
        tts = std::make_unique<Tts>();
        const auto t0 = std::chrono::steady_clock::now();
        if (!tts->load(params)) {
            fprintf(stderr, "voices-check: Tts::load failed (%s, %s)\n", params.talker_path.c_str(), params.mmproj_path.c_str());
            return 1;
        }
        load_ms = ms_since(t0);
    }

    Json out = Json::array();
    std::map<std::string, std::string> sources;
    bool default_ok = false, all_fit = true, all_text = true;
    for (const auto & spec : reg.voices()) {
        const VoiceCodes vc = voice_codes_for(tts.get(), spec, opt);
        Json j{{"id", spec.id}, {"default", spec.is_default}, {"source", voice_codes_source_name(vc.source)},
               {"ref_frames", vc.ref_frames}, {"ms", vc.ms}, {"error", vc.error}, {"notes", vc.notes},
               {"cache_file", vc.cache_file}};
        sources[spec.id] = voice_codes_source_name(vc.source);
        if (vc.source != VoiceCodesSource::Failed) {
            std::string why;
            const bool fits = voice_fits(vc.voice, params, &why);
            j["fits"] = fits;
            j["fit"] = why;
            // the transcript add_voice will use must be the registry's, whatever the stored file held
            const bool same_text = vc.voice.ref_text == spec.ref_text;
            j["ref_text_is_registry_text"] = same_text;
            all_text = all_text && same_text;
            all_fit = all_fit && fits;
            if (fits && tts) {
                const auto t0 = std::chrono::steady_clock::now();
                j["add_voice_ok"] = tts->add_voice(vc.voice);
                j["add_voice_ms"] = ms_since(t0);
                all_fit = all_fit && j["add_voice_ok"].get<bool>();
            }
            if (spec.is_default) {
                default_ok = fits && (!tts || j.value("add_voice_ok", false));
            }
        }
        out.push_back(j);
    }
    Json checks = Json::array();
    bool ok = true;
    for (const auto & [id, src] : expect) {
        const auto it = sources.find(id);
        const bool hold = it != sources.end() && it->second == src;
        checks.push_back(Json{{"expect", id + "=" + src}, {"got", it == sources.end() ? "<no such voice>" : it->second}, {"ok", hold}});
        ok = ok && hold;
    }
    ok = (expect.empty() ? default_ok : ok && all_fit) && all_text;
    print(Json{{"mode", "codes"}, {"encode", encode}, {"tts_load_ms", load_ms}, {"cache_dir", expand_user(opt.cache_dir)},
               {"source_path", reg.source_path()},
               {"params", Json{{"n_ctx", params.n_ctx}, {"max_frames", params.max_frames}, {"lang", params.lang}}},
               {"voices", out}, {"expect", checks}, {"ok", ok}});
    return ok ? 0 : 1;
}

}  // namespace

GroupResult voices_selftest_group(const std::string & group, const Json & cases) {
    if (group == "registry") return run_group(cases, registry_case);
    if (group == "resolve") return run_group(cases, resolve_case);
    if (group == "config") return run_group(cases, config_case);
    if (group == "voice_cache_key") return run_group(cases, cache_key_case);
    if (group == "llm_url_split") return run_group(cases, url_case);
    return GroupResult{};
}

int voices_main(int argc, char ** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    try {
        if (mode == "registry" && argc == 2) return check_registry();
        if (mode == "config" && argc == 2) return check_config();
        if (mode == "codes") return check_codes(argc - 1, argv + 1);
    } catch (const ConfigError & e) {
        fprintf(stderr, "voices-check: configuration error: %s\n", e.what());
        return 1;
    }
    usage();
    return mode == "--help" || mode == "-h" ? 0 : 2;
}

}  // namespace gwtool
}  // namespace eb

namespace {

// Never called.  References every function of config.h and voices.h, so a missing definition fails the
// link (interfaces §2 "Link probes").
#if defined(__GNUC__) || defined(__clang__)
__attribute__((used))
#endif
void link_probe(eb::Tts * tts) {
    using namespace eb;
    const Settings s = Settings::from_env(Settings::Mode::Tool, [](const char *) -> const char * { return nullptr; });
    (void) s.asr_context();
    VoiceRegistry r = VoiceRegistry::load(s);
    VoiceRegistry r2(std::vector<VoiceSpec>{}, "x");
    (void) r.default_voice();
    (void) r.get("x");
    (void) r.resolve(std::nullopt);
    (void) r.public_json();
    (void) voice_codes_for(tts, VoiceSpec{}, VoiceCodesOptions{});
    (void) voice_codes_source_name(VoiceCodesSource::Stored);
    (void) voice_codes_cache_key("", "", "", 0, 0);
    (void) sha256_file_hex("");
    (void) voice_fits(TtsVoice{}, TtsParams{});
}

}  // namespace
