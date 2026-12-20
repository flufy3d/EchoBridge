#pragma once

// Voice registry and per-voice codec codes (phase 3 plan §4.11; port of src/echobridge/voices.py,
// frozen by test_http.py:449-568 and test_context.py:1005).
//
// Owner: the "voices" module agent (config + voices).
//
// Threads: VoiceRegistry::load() and voice_codes_for() run on the loader thread only, before ready
// (main() builds the registry before listen() so /voices can answer while models load; the loader
// computes the codes).  After that the registry is immutable and read without locks by any thread
// (HTTP handlers for /voices, readers for session.create).  No locks here.

#include "config.h"
#include "tts.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace eb {

using Json = nlohmann::ordered_json;

inline constexpr const char * kDefaultVoiceId = "mingyue_v1";  // voices.py DEFAULT_VOICE_ID

// One usable voice (voices.py VoiceSpec).
struct VoiceSpec {
    std::string id;            // ^[a-z0-9_]{4,80}$ after strip
    std::string name;          // display name; the id when absent
    std::string description;   // "" when absent or not a string
    std::string ref_audio;     // voices.py _resolve_path: "~" expanded; relative -> registry dir, realpath'd
    std::string ref_text;      // inline ref_text (stripped) or the stripped ref_text_file content
    bool is_default = false;
};

// voices.py VoiceRegistry + load_voice_registry (§4.11.1).
class VoiceRegistry {
public:
    // The configured registry: TTS_VOICE_REGISTRY ("~" expanded), else <TTS_VOICE_DIR>/voices.json.
    // Keeps the usable entries (id rule, existing ref_audio relative to the registry file's dir, inline
    // ref_text wins over a non-empty ref_text_file), first of a duplicate id, file order.  Default rules
    // 1-4 (registry `default` if listed; TTS_VOICE_ID if listed; else the legacy TTS_REF_AUDIO +
    // TTS_REF_TEXT voice is appended and becomes default; else the first voice).  Missing or unusable
    // file -> the auto-registry (candidate_3/1/2.wav + reference.txt: mingyue_v1 月月 default,
    // mingyue_xixi_v1 汐汐, mingyue_nuonuo_v1 糯糯), else the single legacy voice (TTS_REF_AUDIO relative to
    // the CWD).  Never throws: an exception falls back to the single legacy voice, as Py does.
    // Logs at WARNING what it skipped and why (never file contents).  Thread: main() / loader; blocks
    // on file I/O only.
    static VoiceRegistry load(const Settings & s);

    // voices.py VoiceRegistry.__post_init__: at least one voice, unique ids, default listed; else
    // throws std::invalid_argument.  Marks is_default on the default entry.
    VoiceRegistry(std::vector<VoiceSpec> voices, std::string default_id);
    VoiceRegistry() = default;  // empty; only as a placeholder before load()

    const std::vector<VoiceSpec> & voices() const { return voices_; }
    const std::string & default_id() const { return default_id_; }
    const VoiceSpec & default_voice() const;
    // the registry file load() read ("" for the auto/legacy fallback); for logging
    const std::string & source_path() const { return source_path_; }

    // voices.py get: id stripped (py_strip); nullptr when blank or unknown
    const VoiceSpec * get(const std::string & id) const;

    // voices.py resolve (§4.11.1): nullopt (JSON null/absent) or blank -> default, fallback false;
    // unknown -> default, fallback true.  The caller passes Python str() of a non-string voice value
    // (text.h py_str, §4.4.3).
    struct Resolved {
        const VoiceSpec * spec = nullptr;  // never null on a loaded registry
        bool fallback = false;
    };
    Resolved resolve(const std::optional<std::string> & id) const;

    // GET /voices body (voices.py public): {"default", "voices":[{"id","name","description","default"}]},
    // no paths.  Key order as Python's dict.
    Json public_json() const;

private:
    std::vector<VoiceSpec> voices_;
    std::string default_id_;
    std::string source_path_;
};

// ---- codec codes per voice (§4.11.2-3) -----------------------------------------------------------

enum class VoiceCodesSource {
    Stored,   // <dir of ref_audio>/<id>.voice.json: id and stripped ref_text match and ref_audio_sha256 = sha256(WAV)
    Cache,    // <cache_dir>/<voice_codes_cache_key(...)>.voice.json
    Encoded,  // Tts::encode_voice at load time, then saved to the cache (when write_cache)
    Failed,   // none of the above worked (error says why)
};

struct VoiceCodesOptions {
    std::string mmproj_path;                                 // the TTS mmproj (TTS_MMPROJ_GGUF): part of the cache key
    std::string cache_dir = "~/.cache/echobridge/voice-codes";
    bool use_stored = true;
    bool use_cache = true;
    bool allow_encode = true;   // needs a Tts; false = CPU-only check of the stored/cache steps
    bool write_cache = true;    // after an encode
};

struct VoiceCodes {
    TtsVoice voice;                         // id = spec.id and ref_text = spec.ref_text (the ICL transcript
                                            // Py uses, whatever the file held); valid unless source == Failed
    VoiceCodesSource source = VoiceCodesSource::Failed;
    std::string error;                      // Failed: why (a stored file without ref_audio_sha256 is a WARNING, not an error)
    int ref_frames = 0;                     // ref_codes.size() / n_codebooks (the loader logs it, §4.11.3)
    double ms = 0;                          // wall time of this call
    // added by the voices module (additive): each step that was skipped and why (a stored file
    // without ref_audio_sha256 or with another WAV's hash, an unreadable cache entry, a failed cache
    // write); every one is also logged at WARNING
    std::vector<std::string> notes;
    std::string cache_file;                 // the step-2 cache path for this voice ("" when it could not be keyed)
};

const char * voice_codes_source_name(VoiceCodesSource s);  // "stored" | "cache" | "encoded" | "failed"

// §4.11.2 steps 1-3, in order.  tts: loaded, or nullptr (then step 3 is skipped and an uncached
// voice is Failed).  Thread: loader only, before the TTS worker starts (TtsWorker::tts(), speech.h);
// blocks on file I/O and, for step 3, on Tts::encode_voice (GPU, ~1 s per clip est.).  Does not call
// Tts::add_voice: the loader does, after voice_fits().
VoiceCodes voice_codes_for(Tts * tts, const VoiceSpec & spec, const VoiceCodesOptions & opt);

// The cache file name stem (§4.11.2 step 2): lower-case hex sha256 of
// WAV bytes || 0x00 || ref_text || 0x00 || realpath(mmproj) || 0x00 || decimal size || 0x00 || decimal mtime_ns.
// Pure function (selftest group "voice_cache_key").
std::string voice_codes_cache_key(const std::string & wav_bytes, const std::string & ref_text,
                                  const std::string & mmproj_realpath, uint64_t mmproj_size, int64_t mmproj_mtime_ns);

// Lower-case hex sha256 of a file's bytes; "" when unreadable.  (voices.cpp uses OpenSSL's EVP directly;
// it does not depend on text.cpp.)
std::string sha256_file_hex(const std::string & path);

// §4.11.3: whether the voice's prompt fits TtsParams::n_ctx with frames = min(max_frames, n_ctx - 128)
// output frames (tts.cpp:301).  Confirmed formula (Tts::synthesize -> the fork's
// mtmd_helper_gen_audio_set_input, mtmd-helper-gen.cpp:259-348): prompt rows = 3 (role) + codec prefix
// (4 with a language, 3 for "auto"/"") + 1 (speaker) + 1 (codec_pad) + 1 (codec_bos) + ref_frames
// (ICL: ref_text and ref_codes non-empty; the text to speak rides on the frames and adds no row); each
// frame then decodes one row (mtmd-helper-gen.cpp:498-507; fused path :807).  fits = rows + frames <=
// n_ctx, so 118 reference frames (9.44 s) at n_ctx 640, max_frames 512, lang "chinese"; mingyue_v1 has
// 86 (96 rows).  llama pads the KV to 768 cells (llama-context.cpp:395), which this check leaves as slack.
// Also false for malformed codes (no speaker embedding, n_codebooks <= 0, no codes or not a multiple).
// false -> the voice stays listed, is reported in /readyz voices_failed and synthesizes with the
// default voice; a failed default voice keeps the gateway unready.  why: a short reason for the log.
bool voice_fits(const TtsVoice & voice, const TtsParams & params, std::string * why = nullptr);

}  // namespace eb
