#pragma once

// The text side of the ASR engine: pure string functions that must match the
// Python they replace byte for byte (checked by echobridge-asr-bench --selftest
// against cases from scripts/qwen3asr_text_cases.py).

#include <cstdint>
#include <string>
#include <vector>

namespace eb {

// str.isspace() of one code point: Unicode White_Space minus U+180E plus 0x1C..0x1F (Python's set,
// also re's \s for str patterns).  Used by py_strip and by the gateway's text code (phase 3 plan §3.2).
bool py_isspace(uint32_t cp);

// str.strip(): the str.isspace set (Unicode White_Space minus U+180E plus 0x1C..0x1F)
std::string py_strip(const std::string & s);

// bytes.decode("utf-8", errors="replace"): each maximal invalid subsequence becomes U+FFFD
std::string utf8_fix(const std::string & s);

// vLLM's detokenizer (tokenizers DecodeStream, skip_special_tokens) over per-token byte pieces:
// the text grows only at token boundaries where the decoded text does not end in U+FFFD, and
// nothing is flushed at the end, so an unfinished last character (a token cap) is dropped.
// Inside the text, invalid bytes become U+FFFD as in utf8_fix.
std::string utf8_stream_decode(const std::vector<std::string> & pieces);

// NFC as the Qwen3-ASR tokenizer's normalizer does it (vLLM's tokenizer.encode applies it;
// llama.cpp's Qwen2 BPE does not).  Tables: asr_nfc_tables.inc.  Invalid bytes pass through.
std::string utf8_nfc(const std::string & s);

// config.py build_asr_context: "专有名词：" + "、".join(stripped non-empty terms), "" when none
std::string asr_context_from_hotwords(const std::vector<std::string> & terms);

// vLLM _sanitize_transcription_user_text: drop <|...|> and <asr_text> until nothing changes; no strip
std::string asr_sanitize_context(const std::string & s);

// the gateway's language setting -> request code: "Chinese"/"zh" -> "zh"; "" = auto; others lower-cased
std::string asr_language_code(const std::string & lang);

// the prompt's language name (vLLM: whisper table on the code): "zh"/"Chinese" -> "Chinese"; "" = auto
std::string asr_language_name(const std::string & lang);

// vLLM post_process_output (the text after the last <asr_text>) + the gateway's str.strip()
std::string asr_post_process(const std::string & raw);

}  // namespace eb
