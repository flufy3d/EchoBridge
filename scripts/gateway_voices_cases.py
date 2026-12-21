#!/usr/bin/env python3
"""Selftest cases for the C++ gateway's config + voices module, computed by the real Python.

Runs src/echobridge/config.py (Settings.from_env), voices.py (load_voice_registry, resolve, public)
and llm_deepseek.py (_models_url, with httpx's view of each URL as a cross-check) on synthetic
environments and synthetic registry trees, and writes the groups the C++ module claims
(var/bench/phase9/phase3_interfaces.md §6.3, §7):

    registry         voices.py on the trees under var/gateway_selftest/voices_trees/ (created here):
                     public list (JSON and its exact bytes), default, and per voice ref_audio/ref_text
    resolve          VoiceRegistry.resolve on some of those registries
    config           env maps -> every Settings field, or the key of the first ConfigError
    voice_cache_key  the §4.11.2 step-2 cache key (hashlib)
    llm_url_split    LLM_URL -> origin, request path, models path (llm_deepseek.py _models_url)

Where the C++ server deliberately differs from Python (phase 3 plan §4.1.1, §0 Config, §4.1.3), the
expectation is Python's result with that documented change applied, never a hand-written answer:
see chg_env() and cpp_only().  Synthetic values only: no real env file is read, the keys are fake.

    cd /mnt/e/Projects/EchoBridge
    ~/.venvs/echobridge/bin/python scripts/gateway_voices_cases.py
    LD_LIBRARY_PATH=$HOME/build/fork-snap/bin <build>/echobridge-gateway-tool \\
        --selftest var/gateway_selftest/voices_cases.json
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Iterator

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import httpx  # noqa: E402

from echobridge import config as cfg  # noqa: E402
from echobridge import voices as vc  # noqa: E402
from echobridge.llm_deepseek import DeepSeekLLM  # noqa: E402

OUT = REPO / "var" / "gateway_selftest" / "voices_cases.json"
TREES = REPO / "var" / "gateway_selftest" / "voices_trees"
P = "ECHOBRIDGE_"

# The keys the C++ server reads (§4.1.2), in config.py's argument order (config.py:273-433), which is
# the order Settings::from_env checks them in.  kind: how config.py parses the key.
CPP_KEYS: list[tuple[str, str]] = [
    ("DEV", "bool"), ("TOKEN", "token"),
    ("BIND", "str_or_default"), ("PORT", "int"),
    ("VAD_ENDPOINT_MS", "int"), ("VAD_MIN_SPEECH_MS", "int"), ("VAD_MAX_SPEECH_MS", "int"),
    ("VAD_PRE_ROLL_MS", "int"), ("VAD_PLAYBACK_PRE_ROLL_MS", "int"), ("VAD_LONG_PRE_ROLL_MS", "int"),
    ("VAD_LONG_PRE_ROLL_AFTER_MS", "int"), ("VAD_TAIL_PAD_MS", "int"), ("VAD_SPECULATIVE_LEAD_MS", "int"),
    ("VAD_SPECULATIVE_LONG_LEAD_MS", "int"), ("VAD_SPECULATIVE_LONG_AFTER_MS", "int"), ("VAD_START_MS", "int"),
    ("SILERO_THRESHOLD", "float"), ("SILERO_START_THRESHOLD", "float"),
    ("VAD_START_GAP_WINDOWS", "int"), ("VAD_SHORT_CARRY_MS", "int"), ("FULL_DUPLEX", "bool"),
    ("ASR_LANGUAGE", "str_keep_empty"), ("ASR_MAX_NEW_TOKENS", "int"), ("ASR_HOTWORDS", "phrases"),
    ("TTS_FAILURE_DRAIN_S", "float"), ("TTS_MAX_NEW_TOKENS", "int"), ("TTS_CODEC_CHUNK_RAMP", "ints"),
    ("TTS_VOICE_ID", "str_or_default"), ("TTS_VOICE_DIR", "str_or_default"), ("TTS_VOICE_REGISTRY", "str"),
    ("TTS_REF_AUDIO", "verbatim"), ("TTS_REF_TEXT", "verbatim"),
    ("LLM_URL", "verbatim"), ("LLM_MODEL", "str_py_keeps_empty"), ("LLM_API_KEY", "str"),
    ("LLM_MAX_TOKENS", "int"), ("LLM_TEMPERATURE", "float"), ("LLM_FIRST_TOKEN_TIMEOUT_S", "float"),
    ("LLM_TOTAL_TIMEOUT_S", "float"), ("LLM_THINKING", "choice"), ("LLM_PREWARM", "bool"),
    ("TOOL_TIMEOUT_S", "float"), ("LOG_LEVEL", "verbatim"),
]
# Phase 4 (phase4_interfaces.md §5.4): LLM_SPECULATIVE left CPP_KEYS (C++ no longer reads it, D1; it is in the
# ignored_keys case now); PREEMPT (bool, default true) and PREEMPT_GGUF (a GGUF path) are C++-only keys.
CPP_ONLY = ["TTS_TALKER_GGUF", "TTS_MMPROJ_GGUF", "ASR_GGUF", "ASR_MMPROJ_GGUF", "VAD_GGUF", "PREEMPT_GGUF", "PREEMPT",
            "FAULT_INJECT"]
KIND = dict(CPP_KEYS)
GGUF_DEFAULTS = {
    "TTS_TALKER_GGUF": "~/models/echobridge/qwen3tts-0.6b-talker-q8_0.gguf",
    "TTS_MMPROJ_GGUF": "~/models/echobridge/qwen3tts-0.6b-mmproj-q8_0.gguf",
    "ASR_GGUF": "~/models/echobridge/qwen3asr-0.6b-text-q8_0.gguf",
    "ASR_MMPROJ_GGUF": "~/models/echobridge/qwen3asr-0.6b-mmproj-q8_0.gguf",
    "VAD_GGUF": "~/models/echobridge/silero-vad-6.2.3-f32.gguf",
    "PREEMPT_GGUF": "~/models/echobridge/qwen3-0.6b-q4_k_m.gguf",
}
FAULT_INJECT_VALUES = ("", "tts_fail", "asr_empty", "asr_echo", "preempt_reject")  # config.cpp; "" = off
INT_MIN, INT_MAX = -(2**31), 2**31 - 1


@contextlib.contextmanager
def case_env(env: dict[str, str], home: str | None = None, cwd: str | None = None) -> Iterator[None]:
    """The case's environment only: every ECHOBRIDGE_* of this process removed, as the C++ side
    sees only the case map; HOME and the working directory as the case says."""
    saved, saved_cwd = dict(os.environ), os.getcwd()
    for k in list(os.environ):
        if k.startswith(P):
            del os.environ[k]
    os.environ.update(env)
    if home is not None:
        os.environ["HOME"] = home
    if cwd is not None:
        os.chdir(cwd)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)
        os.chdir(saved_cwd)


def num(x: float) -> Any:
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return x


# ---------------------------------------------------------------------------------------------- config

def chg_env(env: dict[str, str]) -> dict[str, str]:
    """The env config.py should see to give the C++ result, i.e. the documented changes:
    - §4.1.3: keys C++ does not read are ignored (config.py parses some and can crash on them);
    - §4.1.1 CHG: a blank float is the default (float("") crashes config.py);
    - §0 Config: a blank string is the default where config.py keeps "" (LLM_URL, LLM_MODEL,
      TTS_REF_AUDIO, TTS_REF_TEXT, LOG_LEVEL).  ASR_LANGUAGE keeps "" (auto-detect) as Python does."""
    out = {}
    for k, v in env.items():
        name = k[len(P):] if k.startswith(P) else None
        if name not in KIND:
            continue
        if v.strip() == "" and (KIND[name] in ("float", "verbatim", "str_py_keeps_empty")):
            continue
        out[k] = v
    return out


def out_of_c_int(s: cfg.Settings, name: str) -> bool:
    """The one C++ limit Python lacks: the int keys are C ints (config.h)."""
    return KIND[name] == "int" and not INT_MIN <= getattr(s, name.lower()) <= INT_MAX


# The characters whose str.upper() is ASCII although they are not (config.cpp kUpperToAscii), by a scan
UPPER_TO_ASCII = [chr(c) for c in range(0x80, 0x110000) if not 0xD800 <= c <= 0xDFFF and chr(c).upper().isascii()]


def cpp_log_level(raw: str) -> str:
    """config.cpp py_upper_level: str.upper() for ASCII and for UPPER_TO_ASCII; any other character stays
    (its upper() is non-ASCII as well, so neither string names a level)."""
    return "".join(c.upper() if c.isascii() or c in UPPER_TO_ASCII else c for c in raw)


def log_level_value(level: str) -> int:
    """logging.py:10 getattr(logging, level.upper(), logging.INFO) in the C++ LogLevel numbers: NOTSET ->
    DEBUG, CRITICAL -> ERROR (deviation 9).  BASIC_FORMAT and _STYLES are not levels: Py's startup crashes
    on them (logging.basicConfig raises), the C++ uses INFO (deviation 8)."""
    v = getattr(logging, level.upper(), logging.INFO)
    return {0: 10, 10: 10, 20: 20, 30: 30, 40: 40, 50: 40}[v] if isinstance(v, int) else 20


def first_bad_key(env2: dict[str, str]) -> str:
    """The first key, in config.py's order, whose value makes Settings.from_env raise or is out of the
    C int range.  DEV and TOKEN are one rule (config.py:273-280), named by TOKEN, so they enter together."""
    for i in range(1, len(CPP_KEYS)):
        names = {P + n for n, _ in CPP_KEYS[: i + 1]}
        with case_env({k: v for k, v in env2.items() if k in names}):
            try:
                s = cfg.Settings.from_env()
            except (ValueError, RuntimeError):
                return P + CPP_KEYS[i][0]
        if out_of_c_int(s, CPP_KEYS[i][0]):
            return P + CPP_KEYS[i][0]
    raise AssertionError("no key fails alone")


# httpx's percent-encode sets (_urlparse.py:43-63 PATH_SAFE / QUERY_SAFE) for what can reach them here:
# controls and space are refused first, and '#' / '?' never occur in a path or a query
PATH_UNSAFE, QUERY_UNSAFE = '"<>`{}', '"<>'


def pct(s: str, unsafe: str) -> str:
    return "".join(c if c.isascii() and c not in unsafe else "".join(f"%{b:02X}" for b in c.encode("utf-8")) for c in s)


def drop_dot_segments(path: str) -> str:
    segs = path.split("/")
    if "." not in segs and ".." not in segs:
        return path
    out: list[str] = []
    for seg in segs:
        if seg == ".":
            continue
        if seg == "..":
            if out and out != [""]:
                out.pop()
            continue
        out.append(seg)
    return "/".join(out)


def url_ref(url: str) -> dict[str, Any] | None:
    """The C++ rule for LLM_URL (config.h llm_origin/llm_path; §4.1.1): None = ConfigError; the path is
    httpx's raw_path (dot segments dropped, then percent-encoded).  Checked against httpx for every
    accepted URL in llm_url_cases()."""
    if any(ord(c) <= 0x20 or ord(c) == 0x7F for c in url) or "://" not in url:
        return None
    if any(0xD800 <= ord(c) <= 0xDFFF for c in url):  # invalid UTF-8, as os.environ's surrogate escapes
        return None
    scheme, rest = url.split("://", 1)
    scheme = scheme.lower()
    if scheme not in ("http", "https"):
        return None
    cut = min([i for i in (rest.find("/"), rest.find("?"), rest.find("#")) if i >= 0], default=len(rest))
    authority, tail = rest[:cut], rest[cut:]
    if "@" in authority or any(ord(c) >= 0x80 for c in authority):
        return None
    if authority.startswith("["):
        close = authority.find("]")
        if close < 0:
            return None
        host, after = authority[: close + 1], authority[close + 1:]
        if after and not after.startswith(":"):
            return None
        port = after[1:] if after else ""
        if len(host) <= 2:
            return None
    else:
        host, _, port = authority.partition(":")
        if ":" in port or not host:
            return None
    port_out = ""
    if port:
        if not port.isascii() or not port.isdigit() or not 1 <= int(port) <= 65535:
            return None
        if (scheme, int(port)) not in (("http", 80), ("https", 443)):
            port_out = ":" + str(int(port))
    path, sep, query = tail.split("#", 1)[0].partition("?")
    raw = pct(drop_dot_segments(path), PATH_UNSAFE) or "/"
    if sep:
        raw += "?" + pct(query, QUERY_UNSAFE)
    return {"origin": f"{scheme}://{host.lower()}{port_out}", "path": raw}


def models_url(url: str) -> str:
    return DeepSeekLLM._models_url(url)


def cpp_only(env: dict[str, str], s: cfg.Settings, mode: str) -> tuple[dict[str, Any], str | None]:
    """The fields Python has no code for, by the C++ rules of §4.1.1-2 and Q3, and the key of their
    first error (in Settings::from_env's order: LLM_URL, FAULT_INJECT, then the server's empty key)."""
    f: dict[str, Any] = {}
    for k, d in GGUF_DEFAULTS.items():
        v = env.get(P + k, "")
        f[k.lower()] = os.path.expanduser(v.strip() if v.strip() else d)
    # PREEMPT: config.py's own bool rule (_env_bool), default true; Env::boolean never raises
    with case_env({k: v for k, v in env.items() if k == P + "PREEMPT"}):
        f["preempt"] = cfg._env_bool(P + "PREEMPT", True)
    split = url_ref(s.llm_url)
    if split is None:
        return f, P + "LLM_URL"
    f["llm_origin"], f["llm_path"] = split["origin"], split["path"]
    msplit = url_ref(models_url(s.llm_url))
    assert msplit is not None
    f["llm_models_path"] = msplit["path"]
    fault = env.get(P + "FAULT_INJECT", "").strip().lower()
    if fault not in FAULT_INJECT_VALUES:
        return f, P + "FAULT_INJECT"
    f["fault_inject"] = fault
    if mode == "server" and not s.llm_api_key:
        return f, P + "LLM_API_KEY"
    return f, None


def config_want(env: dict[str, str], mode: str = "tool", home: str | None = None) -> dict[str, Any]:
    env2 = chg_env(env)
    with case_env(env2, home=home):
        try:
            s = cfg.Settings.from_env()
            dev = cfg._env_bool(P + "DEV", True)
        except (ValueError, RuntimeError):
            s = None
    if s is None or any(out_of_c_int(s, name) for name, _ in CPP_KEYS):
        return {"error": True, "key": first_bad_key(env2)}
    with case_env({}, home=home):
        extra, err = cpp_only(env, s, mode)
    if err:
        return {"error": True, "key": err}
    level = cpp_log_level(env2.get(P + "LOG_LEVEL", "INFO"))
    # the stored text may differ from Py's only where both name no level (review finding V2)
    assert level == s.log_level or log_level_value(level) == log_level_value(s.log_level) == 20, (level, s.log_level)
    fields: dict[str, Any] = {
        "bind": s.bind, "port": s.port, "dev": dev, "token": s.token, "log_level": level,
        "log_level_value": log_level_value(s.log_level),
    }
    for name, kind in CPP_KEYS:
        key = name.lower()
        if key in fields or name in ("DEV", "TOKEN"):
            continue
        v = getattr(s, key)
        fields[key] = num(v) if kind == "float" else list(v) if isinstance(v, tuple) else v
    fields["asr_context"] = s.asr_context
    fields.update(extra)
    return {"error": False, "fields": fields}


def config_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def add(cid: str, env: dict[str, str], mode: str = "tool", home: str | None = None) -> None:
        c = {"id": cid, "mode": mode, "env": env, "want": config_want(env, mode, home)}
        if home is not None:
            c["home"] = home
        cases.append(c)

    fake_key = "sk-fake-selftest-key"
    add("defaults_tool", {})
    add("server_with_key", {P + "LLM_API_KEY": fake_key}, "server")
    add("server_no_key", {}, "server")
    add("server_blank_key", {P + "LLM_API_KEY": " \t "}, "server")
    add("tool_blank_key", {P + "LLM_API_KEY": "  "})
    add("server_key_stripped", {P + "LLM_API_KEY": "  " + fake_key + "\n"}, "server")
    all_keys = [n for n, _ in CPP_KEYS] + CPP_ONLY
    add("all_empty", {P + n: "" for n in all_keys})
    add("all_whitespace", {P + n: " \t\u3000 " for n in all_keys})
    # ASR_LANGUAGE: unset = Chinese, set but empty = "" (auto-detect; interfaces §11.1)
    for cid, v in [("asr_language_empty", ""), ("asr_language_ws", "   "), ("asr_language_ideographic_space", "\u3000"),
                   ("asr_language_english", "  English  "), ("asr_language_zh", "zh")]:
        add(cid, {P + "ASR_LANGUAGE": v})
    # ints (config.py _env_int = int(raw))
    for i, v in enumerate([" 8080 ", "+8080", "8_080", "０８０８０", "٣٠٠٠", "\u3000１２\u3000", "-1", "-0", "0012",
                           "1e3", "8080.0", "0x10", "8__0", "_80", "80_", "²", "- 5", "abc", "2147483647",
                           "2147483648", "-2147483648", "-2147483649", "99999999999", "\t\n7\r\x0b\x0c", "7\x1c",
                           "\x1f7", "7\x85", "\xa07\xa0", "7\u2028", "\x857"]):
        add(f"port_{i:02d}", {P + "PORT": v})
    for i, v in enumerate(["250", " 300 ", "1_000", "x", "1.5"]):
        add(f"vad_min_speech_{i}", {P + "VAD_MIN_SPEECH_MS": v})
    # floats (config.py float(raw); blank = default is the CHG)
    for i, v in enumerate(["0.6", " .5 ", "1_0.5", "5.", "inf", "-Infinity", "nan", "+NaN", "1e400", "-1e400", "abc",
                           "0x1p3", "1_e5", "1._5", "1_.5", "1e1_0", ".", "e5", "", "  ", "０.５", "٠٫٥", "infinit",
                           "1e", "+.5e-3", "1E+2", "--1", "4.9e-324", "2.2250738585072014e-308", "0.1",
                           "0.5\x1c", "\x85.5", "\xa0inf\xa0", "\x1e1"]):
        add(f"silero_threshold_{i:02d}", {P + "SILERO_THRESHOLD": v})
    for k in ("SILERO_START_THRESHOLD", "TTS_FAILURE_DRAIN_S", "LLM_TEMPERATURE", "LLM_FIRST_TOKEN_TIMEOUT_S",
              "LLM_TOTAL_TIMEOUT_S", "TOOL_TIMEOUT_S"):
        add(f"float_{k.lower()}_ok", {P + k: "1.25"})
        add(f"float_{k.lower()}_bad", {P + k: "1.2.5"})
    # bools (config.py _env_bool)
    for i, v in enumerate(["1", "true", " TRUE ", "Yes", "On", "\u3000yes\u3000", "0", "false", "no", "off", "2", "y", ""]):
        add(f"full_duplex_{i:02d}", {P + "FULL_DUPLEX": v})
        add(f"llm_prewarm_{i:02d}", {P + "LLM_PREWARM": v})
        add(f"preempt_{i:02d}", {P + "PREEMPT": v})  # Phase 4: C++ only, the same bool rule, default true
    # DEV / TOKEN (config.py:273-280)
    add("dev_off_token_set", {P + "DEV": "0", P + "TOKEN": "tok-1"})
    add("dev_off_token_empty", {P + "DEV": "no", P + "TOKEN": ""})
    add("dev_off_token_blank", {P + "DEV": "false", P + "TOKEN": "  "})
    add("dev_off_token_unset", {P + "DEV": "off"})
    add("dev_on_token_empty", {P + "DEV": "yes", P + "TOKEN": ""})
    add("dev_garbage_token_empty", {P + "DEV": "maybe", P + "TOKEN": ""})
    add("token_stripped", {P + "TOKEN": "  tok-2 \n"})
    add("dev_off_token_error_wins", {P + "DEV": "0", P + "PORT": "x", P + "LLM_URL": "ftp://x"})
    # LLM_THINKING (config.py _env_choice)
    for i, v in enumerate(["enabled", " ENABLED ", "Disabled", "on", "", "  ", "enable"]):
        add(f"llm_thinking_{i}", {P + "LLM_THINKING": v})
    # phrase and int lists
    for i, v in enumerate(["溟月| 小鲸鱼 ||  ", "|||", "  ", "a|b|a", "\u3000x\u3000|y"]):
        add(f"hotwords_{i}", {P + "ASR_HOTWORDS": v})
    for i, v in enumerate(["1,2, 4 ,,8", ",,,", "1,x", "  ", "３,５", "2,4,8,12,25", "1;2", "-1,0"]):
        add(f"ramp_{i}", {P + "TTS_CODEC_CHUNK_RAMP": v})
    # strings: stripped (or default) where config.py strips, verbatim where it does not
    add("strings_mixed", {P + "BIND": "  0.0.0.0 ", P + "TTS_VOICE_ID": "  ", P + "TTS_VOICE_DIR": " /v ",
                          P + "TTS_VOICE_REGISTRY": "  ~/r.json  ", P + "TTS_REF_AUDIO": "  x.wav ",
                          P + "TTS_REF_TEXT": "rel/t.txt", P + "LLM_MODEL": "  m-1  ", P + "LLM_URL": "http://h:9/x"})
    for i, v in enumerate(["debug", " info", "WARNING", "warn", "", "nonsense"]):
        add(f"log_level_{i}", {P + "LOG_LEVEL": v})
    # non-ASCII spellings: Py's upper() makes ASCII of UPPER_TO_ASCII (review finding V2); the rest name
    # no level; BASIC_FORMAT / _STYLES are module attributes that are no level
    for i, v in enumerate(["warn\u0131ng", "cr\u0131t\u0131cal", "\u0131nfo", "deb\u00fcg", "DEBUG\u3000", "Fatal", "notset",
                           "critical", "error", "trace", "basic_format", "ba\u017fic_format", "_\ufb06yles", "_\ufb05yles",
                           "_styles", "d\u00e9bug", "\u0149", "\u01f0", "\ufb13", "\u1e9e", "\u212a", "\u0130nfo", "Warn\u0130ng",
                           "e\u0280\u0280or", "\u0131\u0131\u0131"] + UPPER_TO_ASCII + [c + "x\u00e9" for c in UPPER_TO_ASCII]):
        add(f"log_level_u{i:02d}", {P + "LOG_LEVEL": v})
    # int() refuses more than 4300 digits (sys.int_info.default_max_str_digits): leading zeros count, '_',
    # the sign and spaces do not (review finding V3)
    for i, v in enumerate(["0" * 4299 + "7", "0" * 4300 + "7", "0_" * 4299 + "7", "0_" * 4300 + "7", "\uff10" * 4300 + "7",
                           " " * 9 + "0" * 4299 + "7" + "\u3000", "-" + "0" * 4300 + "5", "+" + "0" * 4299 + "5",
                           "1" * 4300, "1" * 4301, "0" * 4301 + "x", "0" * 5000 + "7"]):
        add(f"int_digits_{i:02d}", {P + "PORT": v})
    add("ramp_digits_bad", {P + "TTS_CODEC_CHUNK_RAMP": "2," + "0" * 4300 + "4"})
    add("ramp_digits_ok", {P + "TTS_CODEC_CHUNK_RAMP": "2," + "0" * 4299 + "4"})
    # LLM_URL (§4.1.1: not http/https exits; blank = default)
    for i, v in enumerate(["ftp://h/x", "   ", "https://h/v1/chat/completions", "h/x", "https://u:p@h/x",
                           "https://h/v1/\u4e2d\u6587/../chat/completions?q=\u00e9\"", "https://h/./a`b/chat/completions#x"]):
        add(f"llm_url_{i}", {P + "LLM_URL": v})
    # FAULT_INJECT (Q3, §3.4)
    # (Phase 4 test #21 adds preempt_reject, fault_inject_6)
    for i, v in enumerate(["tts_fail", " ASR_EMPTY ", "asr_echo", "bogus", "", "tts-fail", "preempt_reject"]):
        add(f"fault_inject_{i}", {P + "FAULT_INJECT": v})
    # GGUF paths: stripped, blank = default, "~" expanded (HOME set by the case)
    add("gguf_paths", {P + "TTS_TALKER_GGUF": "~/m/talker.gguf", P + "ASR_GGUF": "  /abs/asr.gguf  ",
                       P + "VAD_GGUF": "", P + "TTS_MMPROJ_GGUF": "~", P + "ASR_MMPROJ_GGUF": "~/"},
        home="/tmp/eb-selftest-home/")
    # Phase 4: PREEMPT_GGUF follows the same path rule; PREEMPT=0 leaves the path as configured
    add("preempt_gguf_tilde", {P + "PREEMPT_GGUF": "  ~/m/qwen3.gguf \t"}, home="/tmp/eb-selftest-home/")
    add("preempt_gguf_abs", {P + "PREEMPT_GGUF": "/abs/qwen3-0.6b.gguf"})
    add("preempt_gguf_blank", {P + "PREEMPT_GGUF": " \u3000 "}, home="/tmp/eb-selftest-home/")
    add("preempt_off_gguf_set", {P + "PREEMPT": "0", P + "PREEMPT_GGUF": "/nonexistent/qwen3.gguf"})
    # keys C++ ignores (§4.1.3), with values config.py would crash on or act on
    add("ignored_keys", {P + "VAD_THRESHOLD": "abc", P + "ASR_TIMEOUT_S": "x",
                         P + "ASR_URL": "garbage", P + "VAD_BACKEND": "energy", P + "DEVICE_ID": "",
                         P + "TTS_KEEPALIVE_S": "", P + "LLM_KEEPALIVE_S": "y", P + "SILERO_MODEL": "/x.onnx",
                         P + "ENABLE_PROBE": "0", P + "VAD_DUMP_DIR": "/tmp", P + "BB_TAG": "t", P + "ASR_MODEL": "m",
                         P + "LLM_SPECULATIVE": "0"})  # Phase 4 (D1): no longer read by C++
    # error order: config.py's argument order, then LLM_URL, FAULT_INJECT, the server's key
    add("order_port_before_vad", {P + "PORT": "x", P + "VAD_ENDPOINT_MS": "y"})
    add("order_float_before_choice", {P + "SILERO_THRESHOLD": "abc", P + "LLM_THINKING": "x"})
    add("order_ramp_before_url", {P + "TTS_CODEC_CHUNK_RAMP": "q", P + "LLM_URL": "ftp://x"})
    add("order_url_before_fault", {P + "FAULT_INJECT": "bogus", P + "LLM_URL": "ftp://x"})
    add("order_fault_before_key", {P + "FAULT_INJECT": "bogus"}, "server")
    add("order_tool_timeout_before_url", {P + "TOOL_TIMEOUT_S": "z", P + "LLM_URL": "ftp://x"}, "server")
    add("order_range_before_parse", {P + "PORT": "99999999999", P + "VAD_ENDPOINT_MS": "x"})
    add("order_parse_before_range", {P + "PORT": "x", P + "VAD_ENDPOINT_MS": "99999999999"})
    # a realistic deployment-shaped env (fake key)
    add("deployment_shape", {P + "BIND": "127.0.0.1", P + "PORT": "18787", P + "DEV": "1", P + "TOKEN": "tok",
                             P + "LLM_API_KEY": fake_key, P + "ASR_LANGUAGE": "Chinese", P + "ASR_HOTWORDS": "溟月|小鲸鱼",
                             P + "VAD_MIN_SPEECH_MS": "250", P + "SILERO_THRESHOLD": "0.5",
                             P + "SILERO_START_THRESHOLD": "0.35", P + "LOG_LEVEL": "INFO", P + "TTS_VOICE_ID": "mingyue_v1",
                             P + "VAD_BACKEND": "silero", P + "ASR_BACKEND": "vllm", P + "TTS_BACKEND": "vllm_omni"},
        "server")

    # generated numeric strings through int() and float() (seeded)
    rng = random.Random(20261219)
    alphabet = list("0123456789_.eE+- ") + ["\u3000", "１", "٣", "i", "n", "f", "a", "x", "\t", "\x1c", "\x85", "\xa0"]
    for i in range(400):
        v = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 8)))
        add(f"gen_int_{i:03d}", {P + "LLM_MAX_TOKENS": v})
        add(f"gen_float_{i:03d}", {P + "LLM_TEMPERATURE": v})
    return cases


# ---------------------------------------------------------------------------------------------- urls

def llm_url_cases() -> list[dict[str, Any]]:
    urls: list[str | None] = [
        None, "   ", "https://opencode.ai/inference/openai/v1/chat/completions",
        "https://api.deepseek.com/chat/completions", "https://api.deepseek.com/v1/chat/completions",
        "http://127.0.0.1:18799/v1/chat/completions", "http://localhost:8080/completions",
        "https://h/v1/", "https://h/v1///", "https://h", "https://h/", "https://h?x=1",
        "https://h/v1/chat/completions?api-version=2024", "https://h/v1/chat/completions#frag",
        "HTTPS://API.Example.COM/v1/chat/completions", "https://h:443/x", "http://h:80/x", "http://h:8443/x",
        "https://h:00443/x", "http://[::1]:8080/v1/chat/completions", "http://[::1]/x", "https://h/x;p=1",
        "https://h//double//slash/chat/completions", "https://h/a%20b/chat/completions", "http://h:/x",
        "http://H:8080?q", "https://h/chat/completions/", "https://h/completions", "https://h/v1/chat",
        # percent-encoding: the target is httpx's raw_path byte for byte (review finding V1)
        "https://h/v1/\u4e2d\u6587/chat/completions", "https://h/a|b/chat/completions", 'https://h/a"b/chat/completions',
        "https://h/a{b}/chat/completions", "https://h/a^b", "https://h/a`b", "https://h/a<b>",
        "https://h/%zz/chat/completions", "https://h/a\\b", "https://h/v1/chat/completions?q=\u00e9",
        "https://h/v1/chat/completions?", "https://h?x=/completions", "https://h/x;p=1,2+3'4",
        "https://h/\U0001f600/chat/completions", "https://h/a\u00a0b\u3000c\u0085d", "https://h/\u00e9?\u00e9#\u00e9",
        'https://h/x?a"<b>`{c}|^\\', "https://h/a%41b%2Fc%4/%e4\u4e2d", "https://h/%E4%B8%AD/x",
        # dot segments: httpx drops them before quoting (_urlparse.py normalize_path)
        "https://h/v1/./chat/completions", "https://h/v1/../chat/completions", "https://h/../../v1/chat/completions",
        "https://h/v1/..", "https://h/v1/.", "https://h/./", "https://h/a/b/../../..", "https://h/v1/%2e%2e/chat/completions",
        "https://h/v1/.../chat/completions", "https://h/v1/chat/completions/..",
        "https://h/a/./b/../c/./d.e/chat/completions", "https://h/x?a/../b/./c", "https://h/..?q", "https://h/./?",
        "https://h/\u4e2d/../\u6587",
        # refused at startup (Py accepts them and then fails or misroutes every request)
        "ftp://h/x", "h/x", "https:///x", "https://u:p@h/x", "https://h:99999/x", "https://h:0/x",
        "https://h:abc/x", " https://h/x", "https://h/x ", "https://h/a b", "https://h\t/x",
        "https://b\u00fccher.de/x", "http://[::1/x", "https://h:1:2/x", "mailto:x@y", "",
    ]
    cases = []
    for i, url in enumerate(urls):
        effective = cfg.Settings().llm_url if url is None or not url.strip() else url
        ref = url_ref(effective)
        if ref is None:
            want: dict[str, Any] = {"valid": False}
        else:
            m = url_ref(models_url(effective))
            assert m is not None
            want = {"valid": True, "origin": ref["origin"], "path": ref["path"], "models_path": m["path"]}
            # cross-check against what Python sends: httpx's parse of the same strings
            for full, path in ((effective, ref["path"]), (models_url(effective), m["path"])):
                u = httpx.URL(full)
                port = u.port or {"http": 80, "https": 443}[u.scheme]
                host = u.host if ":" not in u.host else f"[{u.host}]"
                origin = f"{u.scheme}://{host}" + ("" if (u.scheme, port) in (("http", 80), ("https", 443)) else f":{port}")
                if full == effective:
                    assert origin == ref["origin"], (full, origin, ref)
                assert u.raw_path.decode("ascii") == path, (full, u.raw_path, path)
        cases.append({"id": f"url_{i:02d}", "url": url, "want": want})
    # invalid UTF-8 in the env value: os.environ holds surrogate escapes, which httpx's quote() cannot
    # encode (every request fails); the C++ refuses it at startup.  JSON cannot carry these bytes: url_hex.
    for i, raw in enumerate([b"https://h/a\xffb", b"https://h/\xe4\xb8", b"https://h/\xc0\xaf", b"https://h/\xed\xa0\x80",
                             b"https://h/x?q=\xff", b"https://h/x#\xff"]):
        decoded = os.fsdecode(raw)
        assert url_ref(decoded) is None, raw
        try:
            httpx.URL(decoded)
        except UnicodeEncodeError:
            pass
        else:
            raise AssertionError(("httpx accepted", raw))
        cases.append({"id": f"url_hex_{i:02d}", "url_hex": raw.hex(), "want": {"valid": False}})
    return cases


# ---------------------------------------------------------------------------------------------- cache key

def cache_key_cases() -> list[dict[str, Any]]:
    rng = random.Random(4112)
    cases = []
    inputs = [
        (b"", "", "", 0, 0),
        (b"RIFF\x00\x00WAVE", "你好呀，我是溟月。", "/home/u/models/echobridge/qwen3tts-0.6b-mmproj-q8_0.gguf", 587000000,
         1766000000123456789),
        (bytes(range(256)) * 3, "line1\nline2\u3000", "/path with spaces/ü.gguf", 1, -1),
        (b"\x00" * 17, "a\x00b", "/x", 2**63 - 1, -(2**63)),
    ]
    for _ in range(12):
        inputs.append((rng.randbytes(rng.randint(0, 4096)), "".join(chr(rng.randint(0x20, 0x9FFF)) for _ in range(rng.randint(0, 40))),
                       "/m/" + str(rng.random()), rng.randint(0, 2**40), rng.randint(-(2**62), 2**62)))
    for i, (wav, text, real, size, mtime) in enumerate(inputs):
        h = hashlib.sha256()
        for part in (wav, b"\0", text.encode("utf-8"), b"\0", real.encode("utf-8"), b"\0", str(size).encode(), b"\0",
                     str(mtime).encode()):
            h.update(part)
        cases.append({"id": f"key_{i:02d}", "wav_hex": wav.hex(), "ref_text": text, "mmproj_realpath": real,
                      "size": size, "mtime_ns": mtime, "want": h.hexdigest()})
    return cases


# ---------------------------------------------------------------------------------------------- registry

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
TEXT = "你好呀，我是溟月，一条住在屏幕里的小鲸鱼。"


def wav(p: Path) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(WAV)
    return str(p)


def text(p: Path, s: str | bytes = TEXT) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(s if isinstance(s, bytes) else s.encode("utf-8"))
    return str(p)


def write_json(p: Path, payload: Any) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(p)


def registry_want(env: dict[str, str], home: str, cwd: str | None) -> dict[str, Any]:
    with case_env(env, home, cwd):
        reg = vc.load_voice_registry(cfg.Settings.from_env())
    pub = reg.public()
    return {
        "public": pub,
        "public_dump": json.dumps(pub, ensure_ascii=False, separators=(",", ":")),
        "default": reg.default_id,
        "voices": [{"id": v.id, "name": v.name, "description": v.description, "ref_audio": str(v.ref_audio),
                    "ref_text": v.ref_text, "default": v.default} for v in reg.voices],
    }


def build_trees() -> list[dict[str, Any]]:
    """One tree per case under TREES; returns [{id, env, home, cwd, note}]."""
    if TREES.exists():
        shutil.rmtree(TREES)
    TREES.mkdir(parents=True)
    trees: list[dict[str, Any]] = []

    def tree(cid: str, note: str, env: dict[str, str], cwd: Path | None = None, home: Path | None = None) -> None:
        d = TREES / cid
        h = home or d / "home"
        h.mkdir(parents=True, exist_ok=True)
        trees.append({"id": cid, "note": note, "env": env, "home": str(h), "cwd": str(cwd) if cwd else None})

    # 1-6: the six test_http.py:449-568 cases
    d = TREES / "t01_keep_valid_in_order"
    wav(d / "voice_a.wav"); text(d / "ref.txt"); text(d / "empty.txt", "  \n"); wav(d / "home" / "voices" / "tilde.wav")
    good = {"ref_audio": "voice_a.wav", "ref_text": TEXT}
    write_json(d / "registry.json", {"default": "rel_voice_v1", "voices": [
        {"id": "first_voice_v1", "name": "第一", "description": "first", "ref_audio": str(d / "voice_a.wav"), "ref_text": TEXT},
        {"id": "Bad-Voice_v1", **good}, {"id": "abc", **good}, {"id": "x" * 81, **good}, "not-an-object",
        {"name": "无 id", **good}, {"id": "missing_audio_v1", "ref_audio": "missing.wav", "ref_text": TEXT},
        {"id": "no_text_v1", "ref_audio": "voice_a.wav"},
        {"id": "empty_text_v1", "ref_audio": "voice_a.wav", "ref_text_file": "empty.txt"},
        {"id": "rel_voice_v1", "ref_audio": "voice_a.wav", "ref_text_file": "ref.txt"},
        {"id": "first_voice_v1", "name": "重复", "description": "dup", **good},
        {"id": "tilde_voice_v1", "name": "波浪", "description": "tilde", "ref_audio": "~/voices/tilde.wav", "ref_text": TEXT},
    ]})
    tree("t01_keep_valid_in_order", "test_http registry_file_keeps_valid_entries_in_order (+ the ~ entry under HOME)",
         {P + "TTS_VOICE_REGISTRY": str(d / "registry.json")})

    for cid, voice_id, missing, note in [
        ("t02_rule2_voice_id_listed", "beta_voice_v1", False, "test_http rule 2: TTS_VOICE_ID listed"),
        ("t03_rule3_legacy_added", "legacy_voice_v1", False, "test_http rule 3: legacy voice appended, default"),
        ("t04_rule4_first", "legacy_voice_v1", True, "test_http rule 4: legacy audio missing, first voice"),
        ("t26_rule3_legacy_bad_id", "Legacy-Voice", False, "rule 3 with a TTS_VOICE_ID the registry would refuse"),
    ]:
        d = TREES / cid
        wav(d / "alpha.wav"); wav(d / "beta.wav"); wav(d / "legacy.wav"); text(d / "legacy.txt")
        write_json(d / "voices.json", {"default": "bogus_voice", "voices": [
            {"id": "alpha_voice_v1", "name": "阿尔法", "description": "a", "ref_audio": "alpha.wav", "ref_text": TEXT},
            {"id": "beta_voice_v1", "name": "贝塔", "description": "b", "ref_audio": "beta.wav", "ref_text": TEXT}]})
        tree(cid, note, {P + "TTS_VOICE_REGISTRY": str(d / "voices.json"),
                         P + "TTS_REF_AUDIO": str(d / ("no-such-legacy.wav" if missing else "legacy.wav")),
                         P + "TTS_REF_TEXT": str(d / "legacy.txt"), P + "TTS_VOICE_ID": voice_id})

    d = TREES / "t05_auto_registry"
    for i in (1, 2, 3):
        wav(d / "voice-dir" / f"candidate_{i}.wav")
    text(d / "voice-dir" / "reference.txt", "\n  " + TEXT + "  \r\n")
    tree("t05_auto_registry", "test_http no_registry_auto_registers_candidate_voices",
         {P + "TTS_VOICE_REGISTRY": "", P + "TTS_VOICE_DIR": str(d / "voice-dir"), P + "TTS_VOICE_ID": "mingyue_v1"})

    d = TREES / "t06_bad_json_single_legacy"
    text(d / "voice-dir" / "voices.json", "{ this is not json"); wav(d / "voice-dir" / "legacy.wav")
    text(d / "voice-dir" / "legacy.txt")
    tree("t06_bad_json_single_legacy", "test_http bad_registry_falls_back_to_single_configured_voice",
         {P + "TTS_VOICE_REGISTRY": "", P + "TTS_VOICE_DIR": str(d / "voice-dir"), P + "TTS_VOICE_ID": "abc_voice_v1",
          P + "TTS_REF_AUDIO": str(d / "voice-dir" / "legacy.wav"), P + "TTS_REF_TEXT": str(d / "voice-dir" / "legacy.txt")})

    # 7+: edge ids, paths, duplicates, text rules, missing files, legacy and auto variants, JSON quirks
    d = TREES / "t07_edge_ids"
    wav(d / "a.wav")
    e = {"ref_audio": "a.wav", "ref_text": "x"}
    write_json(d / "voices.json", {"default": "  padded_id_v1 ", "voices": [
        {"id": "abcd", **e}, {"id": "a" * 80, **e}, {"id": "b" * 81, **e},
        {"id": "  padded_id_v1  ", "name": "  名字  ", "description": "  描述  ", **e},
        {"id": "\u3000wide_space_v1\u3000", **e}, {"id": "tab\tid_v1", **e}, {"id": "ABCD_v1", **e}, {"id": "0000", **e},
        {"id": "with-dash_v1", **e}, {"id": 1234, **e}, {"id": "", **e}, {"id": None, **e},
        {"id": "name_blank_v1", "name": "   ", **e}, {"id": "name_num_v1", "name": 5, "description": 7, **e},
        {"id": "desc_null_v1", "description": None, **e}, {"id": "newline_id_v1\n", **e},
        {"id": "zwsp_id_v1\u200b", **e}, {"id": "abcd", "name": "dup", **e}, {"id": "nbsp_v1\u00a0", **e},
        {"id": "x1c_id_v1\x1c", **e}, {"id": "uni_é_v1", **e}]})
    tree("t07_edge_ids", "id rule ^[a-z0-9_]{4,80}$ after str.strip(); name/description defaults; duplicate keeps first",
         {P + "TTS_VOICE_REGISTRY": str(d / "voices.json")})

    d = TREES / "t08_relative_paths"
    wav(d / "audio" / "a.wav"); wav(d / "reg" / "b.wav"); wav(d / "reg" / "sub" / "c.wav"); wav(d / "home" / "h.wav")
    text(d / "texts" / "t.txt"); wav(d / "real" / "x.wav")
    (d / "reg" / "link").symlink_to("../real")
    write_json(d / "reg" / "voices.json", {"voices": [
        {"id": "dotdot_v1", "ref_audio": "../audio/a.wav", "ref_text": "x"},
        {"id": "dot_v1", "ref_audio": "./b.wav", "ref_text_file": "../texts/t.txt"},
        {"id": "dslash_v1", "ref_audio": "sub//c.wav", "ref_text": "x"},
        {"id": "tilde_v1", "ref_audio": "~/h.wav", "ref_text": "x"},
        {"id": "abs_dot_v1", "ref_audio": str(d / "reg") + "/./sub//c.wav", "ref_text": "x"},
        {"id": "abs_dotdot_v1", "ref_audio": str(d / "reg") + "/../audio/a.wav", "ref_text": "x"},
        {"id": "link_v1", "ref_audio": "link/x.wav", "ref_text": "x"},
        {"id": "link_dotdot_v1", "ref_audio": "link/../audio/a.wav", "ref_text": "x"},
        {"id": "missing_parent_v1", "ref_audio": "nodir/../b.wav", "ref_text": "x"},
        {"id": "spaces_v1", "ref_audio": "  ./b.wav  ", "ref_text": "x"},
        {"id": "tilde_user_v1", "ref_audio": "~nosuchuser_eb/a.wav", "ref_text": "x"},
        {"id": "text_rel_v1", "ref_audio": "b.wav", "ref_text_file": "./../texts//t.txt"},
    ]})
    tree("t08_relative_paths", "relative to the registry file's dir (itself relative to the cwd), .., //, ~, symlinks, "
         "absolute paths normalized but not resolved", {P + "TTS_VOICE_REGISTRY": "reg/voices.json"}, cwd=d)

    d = TREES / "t09_text_rules_duplicates"
    wav(d / "a.wav")
    text(d / "crlf.txt", "  第一行\r\n第二行\r第三行  \r\n"); text(d / "bom.txt", "\ufeff带BOM")
    text(d / "bad.txt", b"\xff\xfe bad"); (d / "dir.txt").mkdir(); text(d / "ws.txt", "\u3000\n\t")
    text(d / "overlong.txt", b"\xc0\xafx"); text(d / "surrogate.txt", b"\xed\xa0\x80x")
    a = {"ref_audio": "a.wav"}
    write_json(d / "voices.json", {"voices": [
        {"id": "inline_wins_v1", **a, "ref_text": "  inline  ", "ref_text_file": "crlf.txt"},
        {"id": "inline_blank_v1", **a, "ref_text": "   ", "ref_text_file": "crlf.txt"},
        {"id": "bom_v1", **a, "ref_text_file": "bom.txt"},
        {"id": "bad_utf8_v1", **a, "ref_text_file": "bad.txt"},
        {"id": "overlong_v1", **a, "ref_text_file": "overlong.txt"},
        {"id": "surrogate_v1", **a, "ref_text_file": "surrogate.txt"},
        {"id": "dir_text_v1", **a, "ref_text_file": "dir.txt"},
        {"id": "ws_text_v1", **a, "ref_text_file": "ws.txt"},
        {"id": "missing_text_v1", **a, "ref_text_file": "nope.txt"},
        {"id": "text_num_v1", **a, "ref_text": 5, "ref_text_file": "crlf.txt"},
        {"id": "dup_v1", **a, "ref_text": "first"}, {"id": "dup_v1", **a, "ref_text": "second", "name": "better"},
        {"id": "audio_dir_v1", "ref_audio": ".", "ref_text": "x"}, {"id": "audio_num_v1", "ref_audio": 5, "ref_text": "x"},
        {"id": "audio_blank_v1", "ref_audio": "  ", "ref_text": "x"},
        {"id": "control_v1", **a, "ref_text": "a\u0001b\u007f\u2028c", "name": "tab\tname\"q\\", "description": "\u0000z"},
    ]})
    tree("t09_text_rules_duplicates", "inline ref_text wins; ref_text_file strict UTF-8 + universal newlines + strip; "
         "duplicates keep the first; no default -> TTS_VOICE_ID; JSON escapes in /voices",
         {P + "TTS_VOICE_REGISTRY": str(d / "voices.json"), P + "TTS_VOICE_ID": "dup_v1"})

    d = TREES / "t10_missing_files"
    write_json(d / "voices.json", {"default": "gone_v1", "voices": [
        {"id": "gone_v1", "ref_audio": "gone.wav", "ref_text": "x"}, {"id": "gone2_v1", "ref_audio": "/nope/x.wav", "ref_text": "x"}]})
    tree("t10_missing_files", "no usable voice -> auto registry -> no candidates -> single legacy voice with missing files",
         {P + "TTS_VOICE_REGISTRY": str(d / "voices.json"), P + "TTS_VOICE_DIR": str(d),
          P + "TTS_REF_AUDIO": str(d / "missing.wav"), P + "TTS_REF_TEXT": str(d / "missing.txt")})

    d = TREES / "t11_legacy_custom_id"
    wav(d / "legacy" / "l.wav"); text(d / "legacy" / "l.txt"); (d / "empty-dir").mkdir()
    tree("t11_legacy_custom_id", "no registry, no candidates: legacy voice with a non-default id, relative to the cwd",
         {P + "TTS_VOICE_DIR": str(d / "empty-dir"), P + "TTS_VOICE_ID": "Custom-Voice",
          P + "TTS_REF_AUDIO": " legacy/./l.wav", P + "TTS_REF_TEXT": "legacy/l.txt"}, cwd=d)

    d = TREES / "t12_auto_text_fallback"
    for i in (1, 2, 3):
        wav(d / "voice-dir" / f"candidate_{i}.wav")
    text(d / "fallback.txt", "备用文本")
    tree("t12_auto_text_fallback", "auto registry: no reference.txt, so TTS_REF_TEXT",
         {P + "TTS_VOICE_DIR": str(d / "voice-dir"), P + "TTS_REF_TEXT": str(d / "fallback.txt")})

    d = TREES / "t13_auto_incomplete"
    wav(d / "voice-dir" / "candidate_1.wav"); wav(d / "voice-dir" / "candidate_3.wav"); text(d / "voice-dir" / "reference.txt")
    wav(d / "l.wav"); text(d / "l.txt", "legacy text")
    tree("t13_auto_incomplete", "candidate_2 missing -> single legacy voice",
         {P + "TTS_VOICE_DIR": str(d / "voice-dir"), P + "TTS_REF_AUDIO": str(d / "l.wav"), P + "TTS_REF_TEXT": str(d / "l.txt")})

    d = TREES / "t14_registry_array"
    for i in (1, 2, 3):
        wav(d / "vd" / f"candidate_{i}.wav")
    text(d / "vd" / "reference.txt"); text(d / "vd" / "voices.json", "[1, 2]")
    tree("t14_registry_array", "voices.json is not an object -> auto registry", {P + "TTS_VOICE_DIR": str(d / "vd")})

    d = TREES / "t15_voices_not_a_list"
    text(d / "voices.json", '{"voices": {"id": "abcd", "ref_audio": "a.wav", "ref_text": "x"}}'); wav(d / "a.wav")
    wav(d / "l.wav"); text(d / "l.txt")
    tree("t15_voices_not_a_list", "voices is an object -> no candidates -> single legacy",
         {P + "TTS_VOICE_REGISTRY": str(d / "voices.json"), P + "TTS_VOICE_DIR": str(d),
          P + "TTS_REF_AUDIO": str(d / "l.wav"), P + "TTS_REF_TEXT": str(d / "l.txt"), P + "TTS_VOICE_ID": "legacy_only_v1"})

    d = TREES / "t16_registry_is_dir"
    (d / "registry_dir").mkdir(parents=True)
    for i in (1, 2, 3):
        wav(d / "vd" / f"candidate_{i}.wav")
    text(d / "vd" / "reference.txt")
    tree("t16_registry_is_dir", "TTS_VOICE_REGISTRY is a directory -> not found -> auto registry",
         {P + "TTS_VOICE_REGISTRY": str(d / "registry_dir"), P + "TTS_VOICE_DIR": str(d / "vd")})

    d = TREES / "t17_json_nan_dupkeys_numbers"
    wav(d / "a.wav")
    text(d / "voices.json", '{"default": NaN, "x": Infinity, "y": -Infinity, "z": 1e400, "w": -1.5E+999, "big": '
                            '123456789012345678901234567890, "voices": [{"id": "first_v1", "id": "second_v1", '
                            '"ref_audio": "a.wav", "ref_text": "t", "n": [0, -0.0, 1e-400, 2.5e+3]}], "v2": [NaN]}')
    tree("t17_json_nan_dupkeys_numbers", "json.loads accepts NaN/Infinity/1e400; a duplicate key keeps the last value",
         {P + "TTS_VOICE_REGISTRY": str(d / "voices.json"), P + "TTS_VOICE_ID": "second_v1"})

    d = TREES / "t18_bom_registry"
    for i in (1, 2, 3):
        wav(d / "vd" / f"candidate_{i}.wav")
    text(d / "vd" / "reference.txt")
    wav(d / "vd" / "a.wav")
    text(d / "vd" / "voices.json", "\ufeff" + json.dumps({"voices": [{"id": "bom_reg_v1", "ref_audio": "a.wav", "ref_text": "x"}]}))
    tree("t18_bom_registry", "a UTF-8 BOM makes json.loads fail -> auto registry", {P + "TTS_VOICE_DIR": str(d / "vd")})

    d = TREES / "t19_tilde_root_eacces"
    wav(d / "a.wav"); wav(d / "l.wav"); text(d / "l.txt")
    write_json(d / "voices.json", {"voices": [{"id": "ok_v1", "ref_audio": "a.wav", "ref_text": "x"},
                                              {"id": "root_v1", "ref_audio": "~root/x.wav", "ref_text": "x"}]})
    tree("t19_tilde_root_eacces", "~root expands through pwd; stat under /root fails EACCES, which is_file raises -> "
         "load_voice_registry falls back to the single legacy voice",
         {P + "TTS_VOICE_REGISTRY": str(d / "voices.json"), P + "TTS_REF_AUDIO": str(d / "l.wav"),
          P + "TTS_REF_TEXT": str(d / "l.txt"), P + "TTS_VOICE_ID": "eacces_legacy_v1"})

    d = TREES / "t20_name_too_long"
    wav(d / "a.wav"); wav(d / "l.wav"); text(d / "l.txt")
    write_json(d / "voices.json", {"voices": [{"id": "ok_v1", "ref_audio": "a.wav", "ref_text": "x"},
                                              {"id": "long_v1", "ref_audio": "n" * 300 + ".wav", "ref_text": "x"}]})
    tree("t20_name_too_long", "a 300-byte path component: whatever errno stat gives decides it, as in Py",
         {P + "TTS_VOICE_REGISTRY": str(d / "voices.json"), P + "TTS_REF_AUDIO": str(d / "l.wav"),
          P + "TTS_REF_TEXT": str(d / "l.txt"), P + "TTS_VOICE_ID": "long_legacy_v1"})

    d = TREES / "t21_nul_relative"
    wav(d / "a.wav"); wav(d / "l.wav"); text(d / "l.txt")
    write_json(d / "voices.json", {"voices": [{"id": "ok_v1", "ref_audio": "a.wav", "ref_text": "x"},
                                              {"id": "nul_v1", "ref_audio": "a\u0000b.wav", "ref_text": "x"}]})
    tree("t21_nul_relative", "a NUL in a relative path: realpath's lstat raises ValueError -> single legacy voice",
         {P + "TTS_VOICE_REGISTRY": str(d / "voices.json"), P + "TTS_REF_AUDIO": str(d / "l.wav"),
          P + "TTS_REF_TEXT": str(d / "l.txt"), P + "TTS_VOICE_ID": "nul_legacy_v1"})

    d = TREES / "t22_nul_absolute"
    wav(d / "a.wav")
    write_json(d / "voices.json", {"voices": [{"id": "ok_v1", "ref_audio": "a.wav", "ref_text": "x"},
                                              {"id": "nul_v1", "ref_audio": str(d) + "/a\u0000b.wav", "ref_text": "x"},
                                              {"id": "nul_text_v1", "ref_audio": "a.wav", "ref_text_file": str(d) + "/t\u0000.txt"}]})
    tree("t22_nul_absolute", "a NUL in an absolute path: is_file is False -> entry dropped",
         {P + "TTS_VOICE_REGISTRY": str(d / "voices.json"), P + "TTS_VOICE_ID": "ok_v1"})

    d = TREES / "t23_symlink_loop"
    wav(d / "a.wav"); wav(d / "l.wav"); text(d / "l.txt")
    (d / "loop").symlink_to("loop")
    write_json(d / "voices.json", {"voices": [{"id": "ok_v1", "ref_audio": "a.wav", "ref_text": "x"},
                                              {"id": "loop_v1", "ref_audio": "loop/x.wav", "ref_text": "x"}]})
    tree("t23_symlink_loop", "Path.resolve on a symlink loop raises RuntimeError -> single legacy voice",
         {P + "TTS_VOICE_REGISTRY": str(d / "voices.json"), P + "TTS_REF_AUDIO": str(d / "l.wav"),
          P + "TTS_REF_TEXT": str(d / "l.txt"), P + "TTS_VOICE_ID": "loop_legacy_v1"})

    d = TREES / "t24_default_blank"
    wav(d / "a.wav")
    write_json(d / "voices.json", {"default": "   ", "voices": [{"id": "alpha_v1", "ref_audio": "a.wav", "ref_text": "x"},
                                                              {"id": "beta_v1", "ref_audio": "a.wav", "ref_text": "y"}]})
    tree("t24_default_blank", "a blank default -> TTS_VOICE_ID (listed)",
         {P + "TTS_VOICE_REGISTRY": str(d / "voices.json"), P + "TTS_VOICE_ID": "beta_v1"})

    d = TREES / "t25_registry_tilde"
    wav(d / "home" / "a.wav")
    write_json(d / "home" / "reg.json", {"default": "home_v1", "voices": [{"id": "home_v1", "ref_audio": "a.wav", "ref_text": "x"}]})
    tree("t25_registry_tilde", "TTS_VOICE_REGISTRY with ~ (HOME = the tree's home)", {P + "TTS_VOICE_REGISTRY": " ~/reg.json "})

    d = TREES / "t27_legacy_relative_resolved"
    wav(d / "real" / "l.wav"); text(d / "real" / "l.txt"); (d / "lnk").symlink_to("real"); (d / "vd").mkdir()
    tree("t27_legacy_relative_resolved", "legacy TTS_REF_AUDIO relative through a symlink is resolved against the cwd; "
         "TTS_REF_TEXT relative is read relative to the cwd",
         {P + "TTS_VOICE_DIR": str(d / "vd"), P + "TTS_REF_AUDIO": "lnk/l.wav", P + "TTS_REF_TEXT": "lnk/l.txt"}, cwd=d)

    d = TREES / "t28_default_home_paths"
    for i in (1, 2, 3):
        wav(d / "home" / ".cache" / "echobridge" / "voices" / "mingyue" / f"candidate_{i}.wav")
    text(d / "home" / ".cache" / "echobridge" / "voices" / "mingyue" / "reference.txt")
    write_json(d / "home" / ".cache" / "echobridge" / "voices" / "mingyue" / "voices.json", {"default": "mingyue_v1", "voices": [
        {"id": "mingyue_v1", "name": "月月", "description": "温暖自然，默认声线", "ref_audio": "candidate_3.wav", "ref_text_file": "reference.txt"},
        {"id": "mingyue_xixi_v1", "name": "汐汐", "description": "明亮活泼，音调偏高", "ref_audio": "candidate_1.wav", "ref_text_file": "reference.txt"},
        {"id": "mingyue_nuonuo_v1", "name": "糯糯", "description": "软糯温柔，音量偏轻", "ref_audio": "candidate_2.wav", "ref_text_file": "reference.txt"}]})
    tree("t28_default_home_paths", "the deployment layout under a synthetic HOME, every key at its code default", {})
    return trees


def registry_cases(trees: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"id": t["id"], "note": t["note"], "env": t["env"], "home": t["home"],
             **({"cwd": t["cwd"]} if t["cwd"] else {}), "want": registry_want(t["env"], t["home"], t["cwd"])}
            for t in trees]


def resolve_cases(trees: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {t["id"]: t for t in trees}
    inputs: list[str | None] = [None, "", "   ", "\u3000", "\t\n", "mingyue_xixi_v1", "  mingyue_xixi_v1  ", "MINGYUE_XIXI_V1",
                                "no_such_voice_v9", "123", "mingyue_v1", "mingyue_v1\u3000", "mingyue_v1\u200b", "rel_voice_v1",
                                " first_voice_v1\n", "tilde_voice_v1", "abc_voice_v1", "None", "abcd", "a" * 80]
    cases = []
    for tid in ("t05_auto_registry", "t01_keep_valid_in_order", "t06_bad_json_single_legacy", "t07_edge_ids"):
        t = by_id[tid]
        with case_env(t["env"], t["home"], t["cwd"]):
            reg = vc.load_voice_registry(cfg.Settings.from_env())
        for i, v in enumerate(inputs):
            spec, fallback = reg.resolve(v)
            cases.append({"id": f"{tid}/{i:02d}", "env": t["env"], "home": t["home"], **({"cwd": t["cwd"]} if t["cwd"] else {}),
                          "in": v, "want": {"id": spec.id, "name": spec.name, "fallback": fallback}})
    return cases


def main() -> int:
    logging.getLogger("echobridge").setLevel(logging.CRITICAL)  # voices.py warns on every broken entry
    if Path.cwd().resolve() != REPO.resolve():
        print(f"run from {REPO}: relative registry cases resolve against the cwd", file=sys.stderr)
        return 2
    trees = build_trees()
    groups = {
        "registry": registry_cases(trees),
        "resolve": resolve_cases(trees),
        "config": config_cases(),
        "voice_cache_key": cache_key_cases(),
        "llm_url_split": llm_url_cases(),
    }
    doc = {
        "generator": "scripts/gateway_voices_cases.py",
        "python": sys.version.split()[0],
        "repo": str(REPO),
        "groups": groups,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    summary = {name: len(cases) for name, cases in groups.items()}
    kinds = {}
    for c in groups["registry"]:
        kinds[c["id"]] = [v["id"] for v in c["want"]["voices"]]
    print(json.dumps({"out": str(OUT), "cases": summary, "registry_voices": kinds}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
