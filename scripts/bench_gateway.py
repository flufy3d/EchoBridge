#!/usr/bin/env python3
"""Phase 6 gateway benchmark: 30 real ASR/TTS/LLM turns over one WSS session.

Measures the same client-side points as the Android app:
  * last speech frame -> transcription.completed (endpoint + ASR)
  * transcription.completed -> first formal audio delta
  * response.cancel -> response.canceled

This is not a 1 h/24 h soak.  It is the short acceptance run described in
docs/BENCHMARK.md; long-running behaviour is covered by the watchdog and by
normal daily use.

PHASE9 Phase 4 (var/bench/phase9/phase4_interfaces.md §10, phase4_plan.md §6, §8.8) adds, without changing
any existing field:
  * per-turn hop-0 fields taken from the turn's FIRST response and never reset by tool hops
    (first_response_id, hop0_*, first_audible_after_asr_ms, hop0_frame_rms[], hop0_frame_arrival_ms[],
    frame_holes_ms[]); no transcript or reply text is persisted;
  * --server-log FILE: joins the server's `preempt`, `hop done`, `hop chat` and greeting lines by response id,
    and the llm.cpp lines by position (contract §9.6): chunk labels (P / cont), junction gaps, dedup, the
    retry cause of hop 0's stream, lead_trim_ms (D10), the G-M comparison of /metrics deltas with log counts;
  * --g MS: silent spans >= G with the five-class attribution and the junction rule (plan §6.1, F48);
    under D9 the wait classes are reported with each turn's cloud_first_ms, not gated;
  * --calibrate-g A1.json A2.json: prints G and exits;
  * --analyze REPORT --server-log LOG [--g MS] --out OUT: the join and the attribution offline;
  * --voice-cancels N: N voice turns cancelled at hop 0's first output_audio.started;
  * --resend REPORT: re-sends only the turns of REPORT that failed with provider HTTP 429 (own scrapes);
  * /metrics scrapes at the start and the end of every run (metrics_start, metrics_end, metrics_delta).
"""

from __future__ import annotations

import argparse
import array
import asyncio
import base64
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.parse
import urllib.request
import wave
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:  # the analysis modes (--analyze, --calibrate-g) and the unit tests run without websockets
    import websockets
except ImportError:  # pragma: no cover - the live bench needs it
    websockets = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TOKEN_FILE = ROOT / "var" / "dev-token"
DEFAULT_WAVS = [
    "var/phase5_question_16k.wav",
    "var/phase5_turn.wav",
    "var/phase5_turn3.wav",
    "var/phase5_turn4.wav",
]
DEFAULT_OUT = "var/bench/phase6.json"


def make_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "name": "set_emotion",
            "description": "改变表情",
            "parameters": {
                "type": "object",
                "properties": {"emotion": {"type": "string", "enum": ["happy", "sad"]}},
                "required": ["emotion"],
            },
        },
        {
            "type": "function",
            "name": "get_time",
            "description": "获取当前时间",
            "parameters": {"type": "object", "properties": {}},
        },
    ]


def session_create() -> dict[str, Any]:
    return {
        "type": "session.create",
        "event_id": "event_create",
        "session": {
            "model": "1.2.6.1",
            "instructions": "",
            "audio": {
                "input": {"format": {"type": "pcm", "rate": 16000}},
                "output": {
                    "format": {"type": "pcm_s16le", "rate": 24000},
                    "voice": "mingyue_v1",
                },
            },
            "tools": make_tools(),
        },
        "extension": {
            "asr": {"extra": {}},
            "tts": {"extra": {}},
            "dialog": {"extra": {"enable_loudness_norm": True}},
        },
    }


def resample_pcm16(frames: bytes, source_rate: int) -> bytes:
    if source_rate == 16000:
        return frames
    try:
        import audioop

        converted, _ = audioop.ratecv(frames, 2, 1, source_rate, 16000, None)
        return converted
    except ImportError:
        pass
    samples = array.array("h")
    samples.frombytes(frames[: len(frames) - (len(frames) % 2)])
    source_count = len(samples)
    target_count = max(1, int(source_count * 16000 / source_rate))
    out = array.array("h")
    for index in range(target_count):
        position = index * source_rate / 16000
        left = int(position)
        right = min(left + 1, source_count - 1)
        fraction = position - left
        out.append(int(samples[left] * (1 - fraction) + samples[right] * fraction))
    return out.tobytes()


def read_wav(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if width != 2 or channels != 1:
        raise SystemExit(f"WAV must be mono PCM16: {path}")
    if len(frames) % 2:
        frames = frames[:-1]
    frames = resample_pcm16(frames, rate)
    return trim_silence(frames), 16000


def trim_silence(frames: bytes, threshold: int = 500) -> bytes:
    samples = array.array("h")
    samples.frombytes(frames)
    if not samples:
        return frames
    first = 0
    last = len(samples) - 1
    while first < len(samples) and abs(samples[first]) < threshold:
        first += 1
    while last > first and abs(samples[last]) < threshold:
        last -= 1
    pad = 1600  # 100 ms of context on each side
    first = max(0, first - pad)
    last = min(len(samples) - 1, last + pad)
    if last <= first:
        return frames
    return samples[first : last + 1].tobytes()


def limit_speech(frames: bytes, max_ms: int) -> bytes:
    if max_ms <= 0:
        return frames
    max_bytes = int(16000 * max_ms / 1000) * 2
    return frames[:max_bytes] if len(frames) > max_bytes else frames


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(p / 100.0 * len(ordered)) - 1)
    return ordered[index]


AUDIO_FRAME_MS = 20.0


def audio_continuity(arrivals: list[float]) -> tuple[float, float]:
    """Total and worst gap in the pacer's 20 ms frame stream.

    A pacer that is fed slower than real time still emits frames until its
    queue empties; the client then hears nothing until the next TTS packet.
    ``stall_ms`` is the sum of those holes, ``gap_max_ms`` the worst one.
    """
    if len(arrivals) < 2:
        return 0.0, 0.0
    frame_s = AUDIO_FRAME_MS / 1000.0
    play_until = arrivals[0] + frame_s
    stall = 0.0
    gap_max = 0.0
    for when in arrivals[1:]:
        if when > play_until:
            gap = when - play_until
            stall += gap
            gap_max = max(gap_max, gap)
            play_until = when + frame_s
        else:
            play_until += frame_s
    return round(stall * 1000.0, 1), round(gap_max * 1000.0, 1)


def stats(values: list[float]) -> dict[str, float | None]:
    present = [float(value) for value in values if value is not None]
    if not present:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "p95": None, "max": None}
    return {
        "n": len(present),
        "mean": round(statistics.mean(present), 1),
        "p50": round(percentile(present, 50) or 0.0, 1),
        "p90": round(percentile(present, 90) or 0.0, 1),
        "p95": round(percentile(present, 95) or 0.0, 1),
        "max": round(max(present), 1),
    }


# ---------------------------------------------------------------------------
# Phase 4: constants, client-side hop-0 fields
# ---------------------------------------------------------------------------

BENCH_VERSION = "phase9-p4-s6c-1"
FRAME_BYTES = 960  # one 20 ms pacer frame of 24 kHz s16le mono
AUDIBLE_FLOOR_RMS = 100  # PHASE9 §1.5.6 / plan §6.1: audible = RMS >= max(100, 5 % of the response's loudest)
AUDIBLE_REL = 0.05
DEAD_AIR_MS = 300.0  # frame-hole threshold (server kDeadAirMs, speech.h)
JUNCTION_SLACK_MS = 20.0  # a junction hole counts only when it is longer than one frame interval (plan §6.1)
G_FLOOR_MS = 300.0
G_STEP_MS = 50.0
G_MIN_SPAN_MS = 20.0  # --calibrate-g population: silent spans of at least one frame interval
CLASSES = ("wait_ok", "wait_retried", "gateway", "fail", "runaway")
PHRASE_OUTCOMES = ("spoken", "filtered", "timeout", "canceled", "error", "off")
DEDUP_OUTCOMES = ("hit", "short_drop", "miss", "no_text", "failed")
# plan §6.1 scope of 冷场: hop 0 ended completed, tool_calls, empty or failed/llm_error
SCOPE_STATUSES = frozenset({"completed", "tool_calls", "empty", "failed/llm_error"})
SERVER_ENDS_IN_SCOPE = frozenset({"completed", "tool_calls", "empty", "failed"})  # contract §5.5
P4_SERIES: tuple[str, ...] = tuple(
    [f'echobridge_preempt_phrases_total{{outcome="{o}"}}' for o in PHRASE_OUTCOMES]
    + [f'echobridge_preempt_dedup_total{{outcome="{o}"}}' for o in DEDUP_OUTCOMES]
    + [f'echobridge_dead_air_spans_total{{class="{c}"}}' for c in CLASSES]
    + ["echobridge_llm_streams_total"]
)


def stats4(values: list[Any]) -> dict[str, Any]:
    """stats() plus statistics.median (G-L2 reads both), for the Phase 4 fields only."""
    present = [float(value) for value in values if value is not None]
    if not present:
        return {"n": 0, "mean": None, "median": None, "p50": None, "p90": None, "p95": None, "max": None}
    return {
        "n": len(present),
        "mean": round(statistics.mean(present), 1),
        "median": round(statistics.median(present), 1),
        "p50": round(percentile(present, 50) or 0.0, 1),
        "p90": round(percentile(present, 90) or 0.0, 1),
        "p95": round(percentile(present, 95) or 0.0, 1),
        "max": round(max(present), 1),
    }


def alnum_fold(text: str) -> str:
    """N(·) of the dedup (text.h alnum_fold): casefold code point by code point, keep str.isalnum."""
    return "".join(ch for ch in "".join(c.casefold() for c in text) if ch.isalnum())


def frame_rms(pcm: bytes) -> list[int]:
    """floor(RMS) of every 960-byte frame (a shorter last frame over its own samples).

    floor keeps every comparison with an integer threshold exact: floor(rms) >= 100 iff the server's
    int64 sum of squares >= 100² × n (speech.cpp's kTrimAudibleRms test)."""
    out: list[int] = []
    for off in range(0, len(pcm), FRAME_BYTES):
        chunk = pcm[off : off + FRAME_BYTES]
        n = len(chunk) // 2
        if n == 0:
            break
        samples = array.array("h")
        samples.frombytes(chunk[: 2 * n])
        if sys.byteorder != "little":
            samples.byteswap()
        out.append(math.isqrt(sum(x * x for x in samples) // n))
    return out


def playback(arrivals_ms: list[float]) -> tuple[list[float], list[float]]:
    """Simulated playback (audio_continuity's model): frame k plays from max(arrival_k, end of frame k-1)
    for 20 ms.  Returns (starts, ends) in the arrivals' unit (ms from t_completed)."""
    starts: list[float] = []
    ends: list[float] = []
    prev_end: float | None = None
    for arrival in arrivals_ms:
        start = arrival if prev_end is None else max(arrival, prev_end)
        prev_end = start + AUDIO_FRAME_MS
        starts.append(start)
        ends.append(prev_end)
    return starts, ends


def client_frame_holes(arrivals_ms: list[float], min_ms: float = DEAD_AIR_MS) -> list[tuple[int, float, float]]:
    """(frame, start_ms, len_ms) of every hole >= min_ms before frame k >= 1 on the playback timeline."""
    _, ends = playback(arrivals_ms)
    holes = []
    for k in range(1, len(arrivals_ms)):
        gap = arrivals_ms[k] - ends[k - 1]
        if gap >= min_ms:
            holes.append((k, round(ends[k - 1], 1), round(gap, 1)))
    return holes


def audible_threshold(rms: list[int]) -> float:
    return max(float(AUDIBLE_FLOOR_RMS), AUDIBLE_REL * max(rms)) if rms else float(AUDIBLE_FLOOR_RMS)


def audible_indices(rms: list[int]) -> list[int]:
    threshold = audible_threshold(rms)
    return [k for k, value in enumerate(rms) if value >= threshold]


HOP0_KEYS = (
    "first_response_id",
    "hop0_first_text_after_asr_ms",
    "hop0_first_audio_after_asr_ms",
    "hop0_endpoint_to_first_audio_ms",
    "first_audible_after_asr_ms",
    "hop0_lead_sent_ms",
    "hop0_frames",
    "hop0_odd_deltas",
    "hop0_frame_rms",
    "hop0_frame_arrival_ms",
    "frame_holes_ms",
    "hop0_status",
    "hop0_done_after_asr_ms",
    "hop0_text_deltas",
    "hop0_doubled_if_spoken",
    "response_ids",
)


def hop0_fields(
    timed: list[tuple[float, dict[str, Any]]], t_completed: float, t_speech_end: float = 0.0
) -> dict[str, Any]:
    """The client-side hop-0 fields of one voice turn (contract §10), from timestamped events.

    ``timed`` holds (arrival time in seconds, event) in arrival order; ``t_completed`` is the arrival of the
    turn's transcription.completed (one of the events).  Hop 0 is the first response event after it.  The
    returned ``_texts`` (first and second text delta, text.done) is in-memory only and is dropped before a
    report is written: no transcript or reply text is persisted."""
    out: dict[str, Any] = {key: None for key in HOP0_KEYS}
    out["_texts"] = None
    if not t_completed:
        return out
    start = None
    for index, (t, event) in enumerate(timed):
        if event.get("type") == "conversation.item.input_audio_transcription.completed" and t == t_completed:
            start = index
    if start is None:
        return out
    after = timed[start + 1 :]
    response_ids: list[str] = []
    for _, event in after:
        rid = event.get("response_id")
        if str(event.get("type", "")).startswith("response.") and isinstance(rid, str) and rid:
            if rid not in response_ids:
                response_ids.append(rid)
    out["response_ids"] = response_ids
    if not response_ids:
        return out
    rid0 = response_ids[0]
    out["first_response_id"] = rid0
    t_text = t_audio = t_done = None
    status = None
    deltas: list[str] = []
    text_done = None
    chunks: list[tuple[float, bytes]] = []
    odd = 0
    for t, event in after:
        if event.get("response_id") != rid0:
            continue
        kind = event.get("type")
        if kind == "response.output_text.delta":
            t_text = t_text if t_text is not None else t
            deltas.append(str(event.get("delta", "")))
        elif kind == "response.output_audio.delta":
            raw = base64.b64decode(event.get("delta", "") or "")
            t_audio = t_audio if t_audio is not None else t
            if len(raw) != FRAME_BYTES:
                odd += 1
            chunks.append((t, raw))
        elif kind == "response.output_text.done":
            text_done = str(event.get("text", ""))
        elif kind == "response.done":
            status = str(event.get("status", ""))
            if event.get("reason"):
                status += "/" + str(event["reason"])
            t_done = t
            break
        elif kind == "response.canceled":
            status = "canceled"
            t_done = t
            break
    pcm = bytearray()
    arrivals: list[float] = []
    for t, raw in chunks:
        pcm += raw
        while len(arrivals) * FRAME_BYTES < len(pcm):
            arrivals.append(t)
    rms = frame_rms(bytes(pcm))

    def rel(value: float | None) -> float | None:
        return round((value - t_completed) * 1000.0, 1) if value is not None else None

    arrival_ms = [round((t - t_completed) * 1000.0, 1) for t in arrivals]
    out["hop0_first_text_after_asr_ms"] = rel(t_text)
    out["hop0_first_audio_after_asr_ms"] = rel(t_audio)
    out["hop0_endpoint_to_first_audio_ms"] = (
        round((t_audio - t_speech_end) * 1000.0, 1) if t_audio is not None and t_speech_end else None
    )
    aud = audible_indices(rms)
    out["first_audible_after_asr_ms"] = arrival_ms[aud[0]] if aud else None
    out["hop0_lead_sent_ms"] = (
        round(arrival_ms[aud[0]] - arrival_ms[0], 1) if aud and arrival_ms else None
    )
    out["hop0_frames"] = len(arrival_ms)
    out["hop0_odd_deltas"] = odd
    out["hop0_frame_rms"] = rms
    out["hop0_frame_arrival_ms"] = arrival_ms
    out["frame_holes_ms"] = [[start, length] for _, start, length in client_frame_holes(arrival_ms)]
    out["hop0_status"] = status
    out["hop0_done_after_asr_ms"] = rel(t_done)
    out["hop0_text_deltas"] = len(deltas)
    first = deltas[0] if deltas else None
    folded_first = alnum_fold(first) if first is not None else ""
    out["hop0_doubled_if_spoken"] = (
        alnum_fold(text_done).startswith(folded_first * 2) if folded_first and text_done is not None else None
    )
    out["_texts"] = {
        "first": first,
        "second": deltas[1] if len(deltas) > 1 else None,
        "released_if_spoken": "".join(deltas[1:]) if len(deltas) > 1 else None,
        "all_text": "".join(deltas) if deltas else None,
        "done": text_done,
    }
    return out


def strip_private(obj: Any) -> Any:
    """Drop every key starting with '_' (in-memory text) before a report is written."""
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Phase 4: server log (contract §9) and the positional llm-line join (§9.6)
# ---------------------------------------------------------------------------

LOG_LINE = re.compile(
    r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}) (DEBUG|INFO|WARNING|ERROR) ([A-Za-z0-9_]+): (.*)$"
)
PREEMPT_INT = ("gen", "chars", "tokens", "n_prompt", "miss_lcp", "miss_contains", "attempts", "http", "stalled", "frames")
PREEMPT_FLOAT = (
    "lock_ms", "prefill_ms", "decode_ms", "gen_ms", "post_ms", "first_audio_ms", "cloud_first_ms",
    "release_ms", "submit_ms", "tail_ms",
)
PREEMPT_FIELDS = (  # contract §9.1, in order
    "response", "gen", "outcome", "stop", "verdict", "chars", "tokens", "n_prompt", "lock_ms", "prefill_ms",
    "decode_ms", "gen_ms", "post_ms", "first_audio_ms", "cloud_first_ms", "release_ms", "submit_ms", "dedup",
    "miss_lcp", "miss_contains", "attempts", "http", "stalled", "end", "frames", "chunk_frames", "capped",
    "holes", "tail_ms", "air",
)
HOP_INT = ("result", "frames", "underruns", "chars", "calls", "dead_air", "hop", "note", "body_bytes")
HOP_FLOAT = ("first_frame_ms", "hop_ms", "stall_max_ms", "lead_trim_ms")
RE_LLM_FIRST = re.compile(r"^llm first content (\d+) ms$")
RE_LLM_STALLED = re.compile(r"^llm stalled (\d+) ms before first content, retry (\d+) in ")
RE_LLM_HTTP_RETRY = re.compile(r"^llm http (\d+), retry in ")
RE_LLM_RETRY = re.compile(r"^llm (.+), retry (\d+) in [0-9.]+s$")
RE_LLM_END = re.compile(r"^llm stream (done|aborted) in (\d+) ms \(attempts (\d+),")
RE_LLM_FAILED = re.compile(r"^llm stream failed in (\d+) ms \(attempts (\d+),[^)]*\): ?(.*)$")


def _num(value: str, kind: type) -> Any:
    try:
        return kind(value)
    except ValueError:
        return value


def parse_int_list(value: str) -> tuple[list[int], int]:
    """A §9.1 list: "-" = empty; at most 32 entries, then ",+N" for the rest."""
    if value in ("", "-"):
        return [], 0
    items: list[int] = []
    more = 0
    for part in value.split(","):
        if part.startswith("+"):
            more = int(part[1:])
        elif part:
            items.append(int(part))
    return items, more


def parse_holes(value: str) -> tuple[list[list[float]], int]:
    """holes=start_ms:len_ms:frame,... ("-" = none; ",+N" overflow) -> [[start, len, frame], ...]."""
    if value in ("", "-"):
        return [], 0
    holes: list[list[float]] = []
    more = 0
    for part in value.split(","):
        if part.startswith("+"):
            more = int(part[1:])
            continue
        bits = part.split(":")
        if len(bits) == 3:
            holes.append([float(bits[0]), float(bits[1]), int(bits[2])])
    return holes, more


def parse_air(value: str) -> dict[str, int]:
    air = {c: 0 for c in CLASSES}
    for part in value.split(","):
        name, _, count = part.partition(":")
        if name in air:
            air[name] = _num(count, int)
    return air


def kv_tokens(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for token in text.split(" "):
        key, sep, value = token.partition("=")
        if sep and key:
            out[key] = value
    return out


def parse_preempt(msg: str) -> dict[str, Any]:
    """The `preempt` line (contract §9.1) -> a dict of every field, typed.  -1.0 stays -1.0."""
    raw = kv_tokens(msg[len("preempt ") :])
    out: dict[str, Any] = {}
    for key, value in raw.items():
        if key in PREEMPT_INT:
            out[key] = _num(value, int)
        elif key in PREEMPT_FLOAT:
            out[key] = _num(value, float)
        elif key in ("chunk_frames", "capped"):
            out[key], more = parse_int_list(value)
            if more:
                out[key + "_more"] = more
        elif key == "holes":
            out[key], more = parse_holes(value)
            if more:
                out["holes_more"] = more
        elif key == "air":
            out[key] = parse_air(value)
        else:
            out[key] = value
    out.setdefault("chunk_frames", [])
    out.setdefault("capped", [])
    out.setdefault("holes", [])
    out.setdefault("air", {c: 0 for c in CLASSES})
    return out


def parse_hop_kv(msg: str, prefix: str) -> dict[str, Any]:
    """`hop done ...` (old and §9.2 forms), `hop chat ...` (§9.3), `greeting done ...` -> typed dict."""
    raw = kv_tokens(msg[len(prefix) :])
    out: dict[str, Any] = {}
    for key, value in raw.items():
        if key in HOP_INT:
            out[key] = _num(value, int)
        elif key in HOP_FLOAT:
            out[key] = _num(value, float)
        elif key in ("chunk_frames", "capped"):
            out[key], more = parse_int_list(value)
            if more:
                out[key + "_more"] = more
        else:
            out[key] = value
    return out


def llm_error_kind(error: str) -> str:
    """The short kind of an llm.cpp failure reason; never the provider's error body."""
    m = re.match(r"http (\d+)", error)
    if m:
        return f"http {m.group(1)}"
    return error.split(":", 1)[0].strip()[:40]


def classify_llm_line(msg: str) -> tuple[str, Any]:
    """('first', ms) | ('retry', cause) | ('end', {...}) | ('other', None) for one `llm` tag message.

    retry causes: 429, 5xx, http_other, connect, stall, other (contract §9.6)."""
    m = RE_LLM_FIRST.match(msg)
    if m:
        return "first", float(m.group(1))
    m = RE_LLM_STALLED.match(msg)
    if m:
        return "retry", "stall"
    m = RE_LLM_HTTP_RETRY.match(msg)
    if m:
        status = int(m.group(1))
        return "retry", "429" if status == 429 else "5xx" if 500 <= status <= 599 else "http_other"
    m = RE_LLM_END.match(msg)
    if m:
        return "end", {"end": m.group(1), "elapsed_ms": float(m.group(2)), "attempts": int(m.group(3)), "error_kind": None}
    m = RE_LLM_FAILED.match(msg)
    if m:
        return "end", {
            "end": "failed", "elapsed_ms": float(m.group(1)), "attempts": int(m.group(2)),
            "error_kind": llm_error_kind(m.group(3)),
        }
    m = RE_LLM_RETRY.match(msg)
    if m:
        why = m.group(1)
        if why.startswith("stall"):
            return "retry", "stall"
        if why.startswith("connect"):
            return "retry", "connect"
        return "retry", "other"
    return "other", None


@dataclass
class LogLine:
    offset: int  # byte offset of the line's first byte in the log file
    ts: str
    level: str
    tag: str
    msg: str


class ServerLog:
    """The echobridge-server log lines this bench reads (timestamped lines only; ggml lines are skipped)."""

    def __init__(self, lines: list[LogLine], path: str = "") -> None:
        self.path = path
        self.lines = lines
        self.preempt_lines: list[dict[str, Any]] = []
        self.preempt: dict[str, dict[str, Any]] = {}
        self.preempt_dups: list[str] = []
        self.hop_done: dict[str, dict[str, Any]] = {}
        self.greeting_done: dict[str, dict[str, Any]] = {}
        self.hop_chat: list[tuple[int, dict[str, Any]]] = []  # (line index, fields)
        self.errors: list[str] = []  # ERROR lines (tag: first 120 chars; no values from the env)
        for index, line in enumerate(lines):
            if line.level == "ERROR":
                self.errors.append(f"{line.tag}: {line.msg[:120]}")
            if line.tag != "session":
                continue
            msg = line.msg
            if msg.startswith("preempt response="):
                fields = parse_preempt(msg)
                fields["_offset"] = line.offset
                self.preempt_lines.append(fields)
                rid = fields.get("response", "")
                if rid in self.preempt:
                    self.preempt_dups.append(rid)
                else:
                    self.preempt[rid] = fields
            elif msg.startswith("hop done "):
                fields = parse_hop_kv(msg, "hop done ")
                self.hop_done.setdefault(fields.get("response", ""), fields)
            elif msg.startswith("hop chat "):
                self.hop_chat.append((index, parse_hop_kv(msg, "hop chat ")))
            elif msg.startswith("greeting done "):
                fields = parse_hop_kv(msg, "greeting done ")
                self.greeting_done.setdefault(fields.get("response", ""), fields)

    @staticmethod
    def parse_bytes(data: bytes, start: int = 0, end: int | None = None) -> list[LogLine]:
        lines: list[LogLine] = []
        offset = 0
        for raw in data.split(b"\n"):
            line_start = offset
            offset += len(raw) + 1
            if line_start < start or (end is not None and line_start >= end):
                continue
            text = raw.decode("utf-8", errors="replace").rstrip("\r")
            m = LOG_LINE.match(text)
            if m:
                lines.append(LogLine(line_start, m.group(1), m.group(2), m.group(3), m.group(4)))
        return lines

    @classmethod
    def from_bytes(cls, data: bytes, start: int = 0, end: int | None = None, path: str = "") -> "ServerLog":
        return cls(cls.parse_bytes(data, start, end), path)

    @classmethod
    def read(cls, path: str | Path, start: int = 0, end: int | None = None) -> "ServerLog":
        return cls.from_bytes(Path(path).read_bytes(), start, end, str(path))

    def window(self, start: int | None, end: int | None) -> "ServerLog":
        """The lines whose first byte lies in [start, end) (None = open)."""
        lo = 0 if start is None else start
        return ServerLog([ln for ln in self.lines if ln.offset >= lo and (end is None or ln.offset < end)], self.path)

    def hop_chat_for(self, response: str) -> list[dict[str, Any]]:
        return [fields for _, fields in self.hop_chat if fields.get("response") == response]

    def llm_window(self, response: str, hop: int = 0) -> dict[str, Any] | None:
        """§9.6: from `hop chat response=X hop=N` up to and including the first `llm stream done|aborted|failed`
        line after it.  Another `hop chat` line inside the window makes the cause `unknown`."""
        index = next(
            (i for i, f in self.hop_chat if f.get("response") == response and f.get("hop") == hop), None
        )
        if index is None:
            return None
        win: dict[str, Any] = {
            "end": None, "attempts": None, "elapsed_ms": None, "error_kind": None, "retries": [],
            "first_content_ms": [], "unknown": False, "complete": False,
        }
        for line in self.lines[index + 1 :]:
            if line.tag == "session" and line.msg.startswith("hop chat "):
                win["unknown"] = True
                continue
            if line.tag != "llm":
                continue
            kind, data = classify_llm_line(line.msg)
            if kind == "first":
                win["first_content_ms"].append(data)
            elif kind == "retry":
                win["retries"].append(data)
            elif kind == "end":
                win.update(data)
                win["complete"] = True
                break
        win["cause"] = "unknown" if win["unknown"] else (win["retries"][0] if win["retries"] else None)
        win["http_429_retries"] = win["retries"].count("429")
        return win

    def llm_summary(self) -> dict[str, Any]:
        """Run-level llm.cpp counts (both arms; arm A has no `hop chat` anchor)."""
        ends: Counter[str] = Counter()
        retries: Counter[str] = Counter()
        failed_kinds: Counter[str] = Counter()
        attempts: list[int] = []
        first: list[float] = []
        for line in self.lines:
            if line.tag != "llm":
                continue
            kind, data = classify_llm_line(line.msg)
            if kind == "first":
                first.append(data)
            elif kind == "retry":
                retries[data] += 1
            elif kind == "end":
                ends[data["end"]] += 1
                attempts.append(data["attempts"])
                if data["error_kind"]:
                    failed_kinds[data["error_kind"]] += 1
        return {
            "streams_done": ends["done"],
            "streams_aborted": ends["aborted"],
            "streams_failed": ends["failed"],
            "attempts_sum": sum(attempts),
            "attempts_max": max(attempts) if attempts else 0,
            "retries_by_cause": dict(retries),
            "failed_kinds": dict(failed_kinds),
            "first_content_ms": stats4(first),
            "hop_chat_lines": len(self.hop_chat),
            "preempt_lines": len(self.preempt_lines),
        }


def gm_log_counts(log: ServerLog) -> dict[str, int]:
    """The /metrics series counted from the log (contract §9.1 G-M): phrases by outcome; dedup over spoken
    lines with an end in scope (dedup=none is the WARN case and adds nothing); dead_air by summing air=;
    llm_streams = `hop chat` lines."""
    counts = {series: 0 for series in P4_SERIES}
    for fields in log.preempt_lines:
        outcome = fields.get("outcome")
        if outcome in PHRASE_OUTCOMES:
            counts[f'echobridge_preempt_phrases_total{{outcome="{outcome}"}}'] += 1
        dedup = fields.get("dedup")
        if outcome == "spoken" and fields.get("end") in SERVER_ENDS_IN_SCOPE and dedup in DEDUP_OUTCOMES:
            counts[f'echobridge_preempt_dedup_total{{outcome="{dedup}"}}'] += 1
        for cls, n in (fields.get("air") or {}).items():
            if cls in CLASSES and isinstance(n, int):
                counts[f'echobridge_dead_air_spans_total{{class="{cls}"}}'] += n
    counts["echobridge_llm_streams_total"] = len(log.hop_chat)
    return counts


# ---------------------------------------------------------------------------
# Phase 4: /metrics
# ---------------------------------------------------------------------------

_SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?[ \t]+(\S+)(?:[ \t]+-?\d+)?$")  # test_http.py:85


def parse_metrics(text: str) -> dict[str, float]:
    """Prometheus text -> {"name{labels}": value} (the _parse_metrics rules of test_http.py)."""
    series: dict[str, float] = {}
    for line in text.split("\n"):
        if not line.strip() or line.startswith("#"):
            continue
        m = _SAMPLE.match(line)
        if not m:
            continue
        try:
            series[m.group(1) + (m.group(2) or "")] = float(m.group(3))
        except ValueError:
            continue
    return series


def metrics_url_for(ws_url: str) -> str:
    parts = urllib.parse.urlsplit(ws_url)
    scheme = "https" if parts.scheme == "wss" else "http"
    return urllib.parse.urlunsplit((scheme, parts.netloc, "/metrics", "", ""))


def metrics_delta(start: dict[str, float] | None, end: dict[str, float] | None) -> dict[str, float] | None:
    if start is None or end is None:
        return None
    return {key: round(end[key] - start[key], 6) for key in end if key in start}


def gm_compare(
    start: dict[str, float] | None, end: dict[str, float] | None, log_counts: dict[str, int] | None
) -> dict[str, Any]:
    """G-M: per Phase 4 series, the /metrics delta, the log-derived count and `equal`."""
    if start is None or end is None:
        return {"available": False, "reason": "no /metrics scrape pair"}
    if log_counts is None:
        return {"available": False, "reason": "no server log window"}
    present = [s for s in P4_SERIES if s in start and s in end]
    if not present:
        return {"available": False, "reason": "the Phase 4 series are absent (a pre-Phase-4 binary, arm A)"}
    series = {}
    for name in present:
        delta = end[name] - start[name]
        series[name] = {"delta": delta, "log": log_counts.get(name, 0), "equal": delta == log_counts.get(name, 0)}
    missing = [s for s in P4_SERIES if s not in present]
    return {
        "available": True,
        "equal": all(v["equal"] for v in series.values()) and not missing,
        "series": series,
        "missing_series": missing,
    }


# ---------------------------------------------------------------------------
# Phase 4: attribution (plan §6.1 rules 1-4, F48) and the server-rule re-derivation (contract §5.3)
# ---------------------------------------------------------------------------


def chunk_index(frame: int, chunk_frames: list[int]) -> int | None:
    """Plan §6.1: frame k belongs to the first chunk i with k < chunk_frames[i]; frames at or after the last
    entry belong to the last chunk (its padded tail)."""
    if not chunk_frames:
        return None
    for i, end in enumerate(chunk_frames):
        if frame < end:
            return i
    return len(chunk_frames) - 1


def ms_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if value < 0 else value


@dataclass
class AttrCtx:
    """What the attribution of one hop-0 response needs."""

    spoken: bool = False  # outcome=spoken: chunk 0 is P
    chunk_frames: list[int] = field(default_factory=list)
    capped: set[int] = field(default_factory=set)
    n_frames: int = 0
    junction_frame: int | None = None  # chunk_frames[0] when P was spoken and chunk 0 ended
    junction_hole: dict[str, Any] | None = None  # {"frame", "start_ms", "len_ms"}: the gap is > 20 ms
    release_ms: float | None = None  # None: nothing released
    clean: bool = False  # attempts == 1 and stalled == 0
    cause: str | None = None  # wait_retried cause (§9.6 join)
    failed: bool = False  # hop 0 ended failed (response.done status failed)


def silent_spans(
    rms: list[int], arrivals_ms: list[float], done_ms: float | None = None, failed: bool = False
) -> list[dict[str, Any]]:
    """Every silent span > 0 on the playback timeline after the response's first audible frame (plan §6.1):
    between consecutive audible frames, and for a failed response from its last audible frame to
    response.done.  Spans after the last audible frame of a completed response do not count."""
    if not rms or not arrivals_ms:
        return []
    n = min(len(rms), len(arrivals_ms))
    rms, arrivals_ms = rms[:n], arrivals_ms[:n]
    starts, ends = playback(arrivals_ms)
    aud = audible_indices(rms)
    spans = []
    for a, b in zip(aud, aud[1:]):
        length = starts[b] - ends[a]
        if length > 1e-6:
            spans.append({"start_ms": round(ends[a], 1), "len_ms": round(length, 1), "from_frame": a, "to_frame": b, "trailing": False})
    if failed and aud and done_ms is not None:
        a = aud[-1]
        length = done_ms - ends[a]
        if length > 1e-6:
            spans.append({"start_ms": round(ends[a], 1), "len_ms": round(length, 1), "from_frame": a, "to_frame": None, "trailing": True})
    return spans


def classify_span(span: dict[str, Any], ctx: AttrCtx) -> str:
    """Plan §6.1 attribution, first rule that applies:
    1 fail: the span ends at a failed response.done;
    2 runaway: the span's silent frames lie in a chunk listed in capped (read as "overlap": the silence comes
      from a capped chunk; ordinal 0 = P when P was spoken);
    3 wait (F48 junction rule): the span contains the junction hole (> 20 ms, P spoken) and that hole starts
      before release_ms (or nothing was released); wait_ok when attempts == 1 and stalled == 0, else
      wait_retried.  A span wholly inside P's frames, a span crossing the junction with no junction hole, and
      every span with P = "" are never wait;
    4 gateway: everything else."""
    if span.get("trailing"):
        return "fail"
    a = span["from_frame"]
    b = span["to_frame"] if span["to_frame"] is not None else ctx.n_frames
    for k in range(a + 1, b):
        ci = chunk_index(k, ctx.chunk_frames)
        if ci is not None and ci in ctx.capped:
            return "runaway"
    if ctx.spoken and ctx.junction_hole is not None:
        j = ctx.junction_hole["frame"]
        if a < j <= b and (ctx.release_ms is None or ctx.junction_hole["start_ms"] < ctx.release_ms):
            return "wait_ok" if ctx.clean else "wait_retried"
    return "gateway"


def classify_hole_bench(frame: int, start_ms: float, ctx: AttrCtx) -> str:
    """The bench class of one client frame hole (>= 300 ms, the server's hole measure), by the same junction
    rule: inside P's frames -> gateway; at the junction frame and before the release -> wait; else gateway."""
    if not ctx.spoken:
        return "gateway"
    j = ctx.junction_frame
    if j is None or frame < j:
        return "gateway"
    if frame == j and (ctx.release_ms is None or start_ms < ctx.release_ms):
        return "wait_ok" if ctx.clean else "wait_retried"
    return "gateway"


def server_hole_class(hole: list[float], pre: dict[str, Any]) -> str:
    """classify_dead_air's per-hole rule (contract §5.3), re-derived from the `preempt` line: P spoken and
    (chunk_frames empty or frame < chunk_frames[0]) -> gateway; else start < release (or no release) ->
    wait_ok / wait_retried by attempts == 1 && !stalled; else gateway."""
    start, _, frame = hole
    spoken = pre.get("outcome") == "spoken"
    cf = pre.get("chunk_frames") or []
    if spoken and (not cf or frame < cf[0]):
        return "gateway"
    release = ms_or_none(pre.get("release_ms"))
    if release is None or start < release:
        return "wait_ok" if pre.get("attempts") == 1 and pre.get("stalled") == 0 else "wait_retried"
    return "gateway"


def server_air_rederived(pre: dict[str, Any]) -> dict[str, int] | None:
    """classify_dead_air counts re-derived from the line (None when the hole list was truncated)."""
    counts = {c: 0 for c in CLASSES}
    if pre.get("end") not in SERVER_ENDS_IN_SCOPE:
        return counts
    if pre.get("holes_more"):
        return None
    if pre.get("end") == "failed" and (pre.get("frames") or 0) >= 1 and (ms_or_none(pre.get("tail_ms")) or 0.0) >= DEAD_AIR_MS:
        counts["fail"] += 1
    if pre.get("outcome") == "spoken" and 0 in (pre.get("capped") or []):
        counts["runaway"] += 1
    for hole in pre.get("holes") or []:
        counts[server_hole_class(hole, pre)] += 1
    return counts


def junction_info(
    spoken: bool, chunk_frames: list[int], arrivals_ms: list[float], rms: list[int]
) -> dict[str, Any]:
    """Junction fields (plan §6.1, the floor rule F53): j = chunk_frames[0] when P was spoken."""
    out: dict[str, Any] = {
        "junction_frame": None, "has_cont": False, "cont_audio_after_asr_ms": None,
        "junction_gap_ms": None, "junction_audible_gap_ms": None, "junction_hole": None,
    }
    n = min(len(arrivals_ms), len(rms))
    if n == 0:
        return out
    starts, ends = playback(arrivals_ms[:n])
    if not spoken:
        out["cont_audio_after_asr_ms"] = round(starts[0], 1)  # no phrase: equals the first audio
        return out
    if not chunk_frames:
        return out
    j = chunk_frames[0]
    out["junction_frame"] = j
    has_cont = len(chunk_frames) >= 2 and n > j and j >= 1
    out["has_cont"] = has_cont
    if not has_cont:
        return out
    out["cont_audio_after_asr_ms"] = round(starts[j], 1)
    gap = max(0.0, starts[j] - ends[j - 1])
    out["junction_gap_ms"] = round(gap, 1)
    if gap > JUNCTION_SLACK_MS:
        out["junction_hole"] = {"frame": j, "start_ms": round(ends[j - 1], 1), "len_ms": round(gap, 1)}
    aud = set(audible_indices(rms[:n]))
    last_p = max((k for k in aud if k < j), default=None)
    first_c = min((k for k in aud if k >= j), default=None)
    if last_p is not None and first_c is not None:
        out["junction_audible_gap_ms"] = round(starts[first_c] - ends[last_p], 1)
    return out


def join_turn(turn: dict[str, Any], slog: ServerLog | None, g_ms: float | None) -> dict[str, Any]:
    """The server-log join and the attribution of one turn (contract §10).  Returns the fields to merge."""
    out: dict[str, Any] = {}
    rid = turn.get("first_response_id")
    rms = turn.get("hop0_frame_rms")
    arrivals = turn.get("hop0_frame_arrival_ms")
    analyzable = isinstance(rms, list) and isinstance(arrivals, list) and rid is not None
    out["analyzable"] = analyzable
    status = turn.get("hop0_status")
    out["in_scope"] = status in SCOPE_STATUSES
    pre = hop0 = win = None
    if slog is not None:
        key = rid or turn.get("response_id")  # pre-Phase-4 reports: the hop done line of the last response
        pre = slog.preempt.get(rid) if rid else None
        hop0 = slog.hop_done.get(key) if key else None
        win = slog.llm_window(rid, 0) if rid else None
        out["server"] = strip_private(pre) if pre else None
        out["server_hop0"] = hop0
        out["lead_trim_ms"] = hop0.get("lead_trim_ms") if hop0 else None
        rids = turn.get("response_ids") or ([key] if key else [])
        out["server_hops"] = [
            {"response": r, "lead_trim_ms": slog.hop_done[r].get("lead_trim_ms"), "frames": slog.hop_done[r].get("frames")}
            for r in rids
            if r in slog.hop_done
        ]
        out["server_hop_chat"] = [
            {k: f.get(k) for k in ("response", "hop", "note", "body_bytes")} for r in rids for f in slog.hop_chat_for(r)
        ]
        out["llm_hop0"] = win
        failed_429: bool | None = None
        if win is not None and win.get("complete"):
            failed_429 = win.get("end") == "failed" and win.get("error_kind") == "http 429"
        out["failed_429"] = failed_429
    if not analyzable:
        return out
    n = min(len(rms), len(arrivals))
    spoken = bool(pre) and pre.get("outcome") == "spoken"
    cf = list(pre.get("chunk_frames") or []) if pre else []
    capped = set(pre.get("capped") or []) if pre else set()
    out["frame_label"] = ["P" if spoken and (not cf or k < cf[0]) else "cont" for k in range(n)]
    jinfo = junction_info(spoken, cf, arrivals, rms)
    out.update({k: v for k, v in jinfo.items() if k != "has_cont"})
    out["hop0_doubled"] = turn.get("hop0_doubled_if_spoken") if spoken else None
    if pre:
        out["frames_match"] = pre.get("frames") == n
        out["padded_tail"] = (n - cf[-1]) if cf else None
    release = ms_or_none(pre.get("release_ms")) if pre else None
    clean = bool(pre) and pre.get("attempts") == 1 and pre.get("stalled") == 0
    cause = None
    if pre and not clean:
        cause = (win or {}).get("cause") if win else None
        if cause is None:
            cause = "stall" if pre.get("stalled") else "unknown"
    ctx = AttrCtx(
        spoken=spoken, chunk_frames=cf, capped=capped, n_frames=n,
        junction_frame=jinfo["junction_frame"], junction_hole=jinfo["junction_hole"],
        release_ms=release, clean=clean, cause=cause, failed=str(status or "").startswith("failed"),
    )
    out["attribution_basis"] = "server" if pre else "client_only"
    holes = []
    for frame, start, length in client_frame_holes(arrivals[:n]):
        ci = chunk_index(frame, cf)
        holes.append({
            "frame": frame, "start_ms": start, "len_ms": length, "class": classify_hole_bench(frame, start, ctx),
            "in_capped_chunk": ci is not None and ci in capped,
            "padded_tail": bool(cf) and n == cf[-1] + 1 and frame == n - 1,
        })
    out["frame_holes"] = holes
    if pre:
        out["server_holes"] = [
            {"frame": int(h[2]), "start_ms": h[0], "len_ms": h[1], "class": server_hole_class(h, pre)}
            for h in pre.get("holes") or []
        ]
        rederived = server_air_rederived(pre)
        out["air_rederived"] = rederived
        out["air_rederived_equal"] = None if rederived is None else rederived == pre.get("air")
    if g_ms is not None:
        done = turn.get("hop0_done_after_asr_ms")
        spans = []
        for span in silent_spans(rms[:n], arrivals[:n], done, ctx.failed):
            if span["len_ms"] < g_ms:
                continue
            cls = classify_span(span, ctx)
            a, b = span["from_frame"], span["to_frame"]
            item = {"start_ms": span["start_ms"], "len_ms": span["len_ms"], "class": cls, "frames": [a, b]}
            item["chunks"] = [chunk_index(a, cf), chunk_index(b, cf) if b is not None else None]
            item["crosses_junction"] = bool(jinfo["junction_frame"] is not None and a < jinfo["junction_frame"] <= (b if b is not None else n))
            if cls in ("wait_ok", "wait_retried"):
                item["cloud_first_ms"] = ms_or_none(pre.get("cloud_first_ms")) if pre else None
                item["release_ms"] = release
                if cls == "wait_retried":
                    item["cause"] = cause
            spans.append(item)
        out["silent_spans"] = spans
        out["g_ms"] = g_ms
    return out


def resend_fields(turn: dict[str, Any]) -> dict[str, Any]:
    """A turn whose hop 0 failed with llm_error and whose stream failed on HTTP 429 (or whose cause is unknown
    because the binary writes no `hop chat` anchor) is a re-send candidate (plan §8.8 429 rule)."""
    if turn.get("hop0_status") != "failed/llm_error":
        return {"resend_candidate": False}
    failed_429 = turn.get("failed_429")
    if failed_429 is True:
        return {"resend_candidate": True, "resend_basis": "hop-0 stream failed on http 429 (llm window)"}
    if failed_429 is None:
        return {"resend_candidate": True, "resend_basis": "failed/llm_error, cause unknown (no llm window): check it was a 429"}
    return {"resend_candidate": False, "resend_basis": "failed, not on http 429"}


def phrase_tallies(turns: list[dict[str, Any]]) -> None:
    """In-memory only (live run): phrase ids by first appearance, and the R7 mimicry flag (the first released
    text starts with an earlier P).  Persists ids and booleans, never text."""
    ids: dict[str, int] = {}
    earlier: list[str] = []
    for turn in turns:
        texts = turn.get("_texts")
        server = turn.get("server")
        if not texts or not server:
            continue
        spoken = server.get("outcome") == "spoken"
        phrase = texts.get("first") if spoken else None
        released = (
            (texts.get("released_if_spoken") if "released_if_spoken" in texts else texts.get("second"))
            if spoken
            else (texts.get("all_text") if "all_text" in texts else texts.get("first"))
        )
        if spoken and phrase is not None:
            turn["hop0_phrase_id"] = ids.setdefault(phrase, len(ids) + 1)
            turn["hop0_phrase_chars"] = len(phrase)
        folded = alnum_fold(released) if released else ""
        turn["hop0_r7_mimic"] = (
            any(alnum_fold(p) and folded.startswith(alnum_fold(p)) for p in earlier) if folded and earlier else None
        )
        if spoken and phrase is not None:
            earlier.append(phrase)


# Written by join_turn / resend_fields; dropped before a re-join (--analyze), so no stale value survives.
# phrase_tallies' fields (hop0_phrase_id, hop0_phrase_chars, hop0_r7_mimic) need the in-memory text: kept.
JOIN_KEYS = (
    "analyzable", "in_scope", "server", "server_hop0", "lead_trim_ms", "server_hops", "server_hop_chat",
    "llm_hop0", "failed_429", "frame_label", "junction_frame", "cont_audio_after_asr_ms", "junction_gap_ms",
    "junction_audible_gap_ms", "junction_hole", "hop0_doubled", "frames_match", "padded_tail",
    "attribution_basis", "frame_holes", "server_holes", "air_rederived", "air_rederived_equal", "silent_spans",
    "g_ms", "resend_candidate", "resend_basis",
)


def analyze_turns(turns: list[dict[str, Any]], slog: ServerLog | None, g_ms: float | None) -> None:
    for turn in turns:
        if "error" in turn:
            continue
        for key in JOIN_KEYS:
            turn.pop(key, None)
        turn.update(join_turn(turn, slog, g_ms))
        turn.update(resend_fields(turn))


def join_voice_cancels(cancels: list[dict[str, Any]], slog: ServerLog | None) -> None:
    """§9.6 for each voice cancel: did hop 0's stream end aborted, and was a 429 backoff running."""
    for item in cancels:
        rid = item.get("response_id")
        if slog is None or not rid:
            continue
        pre = slog.preempt.get(rid)
        item["server_outcome"] = pre.get("outcome") if pre else None
        item["server_end"] = pre.get("end") if pre else None
        win = slog.llm_window(rid, 0)
        item["llm_hop0"] = win
        if win is None:
            item["stream_ended_aborted"] = None
            item["backoff_429_running"] = None
            item["join_note"] = "no `hop chat` anchor (pre-Phase-4 binary) or no stream started"
            continue
        item["stream_ended_aborted"] = (win.get("end") == "aborted") if (win.get("complete") and not win.get("unknown")) else None
        item["backoff_429_running"] = bool(win.get("http_429_retries")) and win.get("end") == "aborted" and not win.get("first_content_ms")


def p4_summary(
    turns: list[dict[str, Any]], slog: ServerLog | None, g_ms: float | None, cancels: list[dict[str, Any]]
) -> dict[str, Any]:
    ok = [t for t in turns if "error" not in t]
    hop0 = [t for t in ok if t.get("hop0_frame_rms") is not None]
    summary: dict[str, Any] = {"bench_version": BENCH_VERSION, "turns_with_hop0": len(hop0)}
    summary["hop0"] = {
        key: stats4([t.get(key) for t in hop0])
        for key in (
            "first_audible_after_asr_ms", "hop0_first_audio_after_asr_ms", "hop0_first_text_after_asr_ms",
            "hop0_endpoint_to_first_audio_ms", "hop0_lead_sent_ms", "hop0_frames",
        )
    }
    holes = [h for t in hop0 for h in (t.get("frame_holes_ms") or [])]
    summary["hop0"]["frame_holes_ms"] = {
        "count": len(holes),
        "turns_with": sum(1 for t in hop0 if t.get("frame_holes_ms")),
        "max_len_ms": max((h[1] for h in holes), default=None),
    }
    summary["hop0"]["status"] = dict(Counter(str(t.get("hop0_status")) for t in hop0))
    summary["hop0"]["tool_hop_turns"] = [t.get("turn") for t in ok if t.get("tool_hops")]
    summary["hop0"]["odd_delta_turns"] = [t.get("turn") for t in hop0 if t.get("hop0_odd_deltas")]
    if cancels:
        valid = [c for c in cancels if c.get("cancel_ms") is not None]
        summary["voice_cancels"] = {
            "n": len(cancels),
            "canceled": len(valid),
            "cancel_ms": stats4([c.get("cancel_ms") for c in valid]),
            "under_300ms": sum(1 for c in valid if c["cancel_ms"] < 300),
            "stale_frames_total": sum(c.get("stale_audio_after_cancel") or 0 for c in cancels),
            "stream_ended_aborted": dict(Counter(
                {True: "true", False: "false"}.get(c.get("stream_ended_aborted"), "unknown") for c in cancels
            )),
            "backoff_429_running": sum(1 for c in cancels if c.get("backoff_429_running")),
        }
    if slog is None:
        return summary
    joined = [t for t in hop0 if t.get("server")]
    scope = [t for t in joined if t.get("in_scope")]
    srv: dict[str, Any] = {
        "turns_joined": len(joined),
        "turns_without_preempt_line": [t.get("turn") for t in hop0 if not t.get("server")],
        "preempt_line_duplicates": len(slog.preempt_dups),
        "outcome": dict(Counter(t["server"].get("outcome") for t in joined)),
        "stop": dict(Counter(t["server"].get("stop") for t in joined)),
        "verdict": dict(Counter(t["server"].get("verdict") for t in joined)),
        "end": dict(Counter(t["server"].get("end") for t in joined)),
    }
    spoken_scope = [t for t in scope if t["server"].get("outcome") == "spoken"]
    dedup = Counter(t["server"].get("dedup") for t in spoken_scope)
    num, den = dedup["hit"] + dedup["short_drop"], dedup["hit"] + dedup["short_drop"] + dedup["miss"]
    srv["dedup"] = dict(dedup)
    srv["dedup_rate"] = {"num": num, "den": den, "rate": round(num / den, 4) if den else None}
    spoken = [t for t in joined if t["server"].get("outcome") == "spoken"]
    srv["phrase_coverage"] = {"spoken": len(spoken), "turns": len(joined), "share": round(len(spoken) / len(joined), 4) if joined else None}
    enabled = [t for t in joined if t["server"].get("stop") != "off"]
    srv["gen_ms"] = stats4([t["server"].get("gen_ms") for t in enabled])
    srv["lock_ms"] = stats4([t["server"].get("lock_ms") for t in enabled])
    srv["deadline_misses"] = sum(1 for t in joined if t["server"].get("stop") == "deadline")
    for key in ("post_ms", "cloud_first_ms", "release_ms", "submit_ms", "first_audio_ms"):
        srv[key] = stats4([ms_or_none(t["server"].get(key)) for t in joined])
    srv["hold_ms"] = stats4([
        ms_or_none(t["server"].get("release_ms")) - ms_or_none(t["server"].get("cloud_first_ms"))
        for t in spoken
        if ms_or_none(t["server"].get("release_ms")) is not None and ms_or_none(t["server"].get("cloud_first_ms")) is not None
    ])
    for key in ("cont_audio_after_asr_ms", "junction_gap_ms", "junction_audible_gap_ms"):
        srv[key] = stats4([t.get(key) for t in joined])
    srv["junction_holes"] = sum(1 for t in joined if t.get("junction_hole"))
    srv["hop0_doubled"] = dict(Counter(str(t.get("hop0_doubled")) for t in spoken))
    srv["lru_hits_on_p"] = sum(1 for t in spoken if (t.get("server_hop0") or {}).get("first_frame_ms", 99.0) < 10.0)
    srv["frames_differ_turns"] = [t.get("turn") for t in joined if t.get("frames_match") is False]
    srv["padded_tail"] = dict(Counter(str(t.get("padded_tail")) for t in joined))
    srv["air_total"] = {c: sum((t["server"].get("air") or {}).get(c, 0) for t in joined) for c in CLASSES}
    srv["air_rederived_mismatch_turns"] = [t.get("turn") for t in joined if t.get("air_rederived_equal") is False]
    srv["attempts"] = stats4([t["server"].get("attempts") for t in joined])
    srv["attempts_gt1_turns"] = [t.get("turn") for t in joined if (t["server"].get("attempts") or 0) > 1]
    ids = Counter(t.get("hop0_phrase_id") for t in spoken if t.get("hop0_phrase_id") is not None)
    srv["distinct_phrases"] = len(ids)
    srv["top_phrase_share"] = round(max(ids.values()) / len(spoken), 4) if ids and spoken else None
    srv["r7_mimicry_turns"] = [t.get("turn") for t in joined if t.get("hop0_r7_mimic")]
    srv["lead_trim_ms_hop0"] = stats4([t.get("lead_trim_ms") for t in hop0])
    srv["lead_trim_ms_all_hops"] = stats4([h.get("lead_trim_ms") for t in hop0 for h in (t.get("server_hops") or [])])
    srv["greeting_lead_trim_ms"] = [g.get("lead_trim_ms") for g in slog.greeting_done.values()]
    # G-L5: cloud streams per hop (cancels excluded); the note once per spoken turn, on hop 0 only
    counted = [t for t in hop0 if t.get("hop0_status") != "canceled"]
    streams = sum(len(t.get("server_hop_chat") or []) for t in counted)
    hops = sum(1 + (t.get("tool_hops") or 0) for t in counted)
    srv["streams_per_hop"] = {
        "streams": streams, "hops": hops, "ratio": round(streams / hops, 4) if hops else None,
        "turns_not_one_per_hop": [
            t.get("turn") for t in counted if len(t.get("server_hop_chat") or []) != 1 + (t.get("tool_hops") or 0)
        ],
    }
    srv["note"] = {
        "spoken_turns": len(spoken),
        "spoken_with_note_on_hop0": sum(
            1 for t in spoken if any(c.get("hop") == 0 and c.get("note") == 1 for c in t.get("server_hop_chat") or [])
        ),
        "notes_on_later_hops": sum(
            1 for t in joined for c in t.get("server_hop_chat") or [] if c.get("hop") != 0 and c.get("note") == 1
        ),
        "notes_on_unspoken_turns": sum(
            1 for t in joined if t["server"].get("outcome") != "spoken"
            for c in t.get("server_hop_chat") or [] if c.get("note") == 1
        ),
    }
    srv["resend_candidates"] = [t.get("turn") for t in ok if t.get("resend_candidate")]
    srv["error_lines"] = len(slog.errors)
    summary["server"] = srv
    if g_ms is None:
        return summary
    scope_all = [t for t in hop0 if t.get("in_scope")]
    by_class: dict[str, Any] = {}
    for cls in CLASSES:
        lens = [s["len_ms"] for t in scope_all for s in t.get("silent_spans") or [] if s["class"] == cls]
        by_class[cls] = {
            "count": len(lens),
            "turns_with": sum(1 for t in scope_all if any(s["class"] == cls for s in t.get("silent_spans") or [])),
            "len_ms": stats4(lens),
        }
    all_spans = [(t, s) for t in scope_all for s in t.get("silent_spans") or []]
    clean = [t for t in scope_all if t.get("server") and t["server"].get("attempts") == 1 and t["server"].get("stalled") == 0]
    clean_wait = [t for t in clean if any(s["class"] == "wait_ok" for s in t.get("silent_spans") or [])]
    gw_turns = sum(1 for t in scope_all if any(s["class"] == "gateway" for s in t.get("silent_spans") or []))
    fh = [h for t in scope_all for h in t.get("frame_holes") or []]
    summary["dead_air"] = {
        "g_ms": g_ms,
        "turns_in_scope": len(scope_all),
        "spans_total": len(all_spans),
        "turns_with_any": sum(1 for t in scope_all if t.get("silent_spans")),
        "worst_span_ms": max((s["len_ms"] for _, s in all_spans), default=None),
        "by_class": by_class,
        "wait_retried_by_cause": dict(Counter(s.get("cause") for _, s in all_spans if s["class"] == "wait_retried")),
        "wait_spans": [  # D9: recorded with each turn's TTFT, not gated
            {"turn": t.get("turn"), "class": s["class"], "start_ms": s["start_ms"], "len_ms": s["len_ms"],
             "cloud_first_ms": s.get("cloud_first_ms"), "release_ms": s.get("release_ms"),
             "attempts": (t.get("server") or {}).get("attempts"), "cause": s.get("cause")}
            for t, s in all_spans if s["class"] in ("wait_ok", "wait_retried")
        ],
        "clean_turns": len(clean),
        "clean_turns_with_wait_ok": len(clean_wait),
        "wait_ok_share_of_clean": round(len(clean_wait) / len(clean), 4) if clean else None,
        "gateway_turn_share": {
            "turns_with": gw_turns, "turns_in_scope": len(scope_all),
            "share": round(gw_turns / len(scope_all), 4) if scope_all else None,
        },
        "gateway_spans": [  # R20: every gateway 冷场 with its chunk position
            {"turn": t.get("turn"), "start_ms": s["start_ms"], "len_ms": s["len_ms"], "frames": s["frames"],
             "chunks": s.get("chunks"), "crosses_junction": s.get("crosses_junction")}
            for t, s in all_spans if s["class"] == "gateway"
        ],
        "runaway_spans": [{"turn": t.get("turn"), "len_ms": s["len_ms"], "chunks": s.get("chunks")} for t, s in all_spans if s["class"] == "runaway"],
        "fail_spans": [{"turn": t.get("turn"), "len_ms": s["len_ms"]} for t, s in all_spans if s["class"] == "fail"],
        "frame_holes_300ms": {"count": len(fh), "by_class": dict(Counter(h["class"] for h in fh))},
    }
    return summary


# ---------------------------------------------------------------------------
# G calibration (plan §6.1: p99 of the span measure over A1 + A2's completed replies)
# ---------------------------------------------------------------------------


def calibrate_g(reports: list[dict[str, Any]], min_span_ms: float = G_MIN_SPAN_MS) -> dict[str, Any]:
    lengths: list[float] = []
    lengths_all: list[float] = []
    n_turns = 0
    per_report = []
    for report in reports:
        mine = 0
        for turn in report.get("turns", []):
            if turn.get("hop0_status") != "completed" or not isinstance(turn.get("hop0_frame_rms"), list):
                continue
            n_turns += 1
            for span in silent_spans(turn["hop0_frame_rms"], turn["hop0_frame_arrival_ms"]):
                lengths_all.append(span["len_ms"])
                if span["len_ms"] >= min_span_ms:
                    lengths.append(span["len_ms"])
                    mine += 1
        per_report.append(mine)
    p99 = percentile(lengths, 99)
    g = max(G_FLOOR_MS, math.ceil(p99 / G_STEP_MS) * G_STEP_MS) if p99 is not None else G_FLOOR_MS
    return {
        "g_ms": g,
        "p99_ms": p99,
        "rule": f"G = max({G_FLOOR_MS:.0f}, ceil(p99 / {G_STEP_MS:.0f}) * {G_STEP_MS:.0f}); p99 nearest rank over silent "
        f"spans >= {min_span_ms:g} ms (one frame interval) after the first audible frame of completed hop-0 replies",
        "min_span_ms": min_span_ms,
        "completed_turns": n_turns,
        "spans": len(lengths),
        "spans_per_report": per_report,
        "span_len_ms": stats4(lengths),
        "diagnostic_all_spans_gt0": {"n": len(lengths_all), "p99_ms": percentile(lengths_all, 99)},
    }


# ---------------------------------------------------------------------------
# Live bench
# ---------------------------------------------------------------------------


class TurnRecorder:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.timed: list[tuple[float, dict[str, Any]]] = []  # Phase 4: (arrival, event), same objects
        self.t_speech_end = 0.0
        self.t_completed = 0.0
        self.t_started = 0.0
        self.t_first_text = 0.0
        self.t_first_audio = 0.0
        self.t_done = 0.0
        self.response_id = ""
        self.done = asyncio.Event()
        self.tool_hops = 0
        self.audio_arrivals: list[float] = []
        self.transcript_chars = 0
        self.transcription_failed = False
        self.error = ""
        self._handled_calls: set[str] = set()
        self._ws: Any = None

    async def read_loop(self) -> None:
        try:
            async for raw in self._ws:
                now = time.perf_counter()
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                self.events.append(event)
                self.timed.append((now, event))
                kind = event.get("type", "")
                if kind == "conversation.item.input_audio_transcription.started":
                    self.t_started = self.t_started or now
                elif kind == "conversation.item.input_audio_transcription.completed":
                    self.t_completed = now
                    self.transcript_chars = len(event.get("transcript", ""))
                elif kind == "conversation.item.input_audio_transcription.failed":
                    self.transcription_failed = True
                    self.done.set()
                elif kind == "response.output_text.delta":
                    self.t_first_text = self.t_first_text or now
                elif kind == "response.output_audio.started":
                    self.t_first_audio = self.t_first_audio or now
                elif kind == "response.output_audio.delta":
                    self.t_first_audio = self.t_first_audio or now
                    self.audio_arrivals.append(now)
                elif kind == "response.function_call_arguments.done":
                    await self._send_tool_results(event)
                elif kind == "response.done":
                    if event.get("status") == "tool_calls":
                        self.tool_hops += 1
                        # The continuation response has new metrics.
                        self.t_first_text = 0.0
                        self.t_first_audio = 0.0
                        self.audio_arrivals.clear()
                        self.response_id = event.get("response_id", self.response_id)
                        continue
                    self.t_done = now
                    self.response_id = event.get("response_id", self.response_id)
                    self.done.set()
                elif kind == "error":
                    self.error = str(event.get("error") or event)
                    self.done.set()
        except Exception:
            self.done.set()

    async def _send_tool_results(self, event: dict[str, Any]) -> None:
        fresh = [
            item
            for item in event.get("items", [])
            if item.get("call_id") and item["call_id"] not in self._handled_calls
        ]
        if not fresh:
            return
        for item in fresh:
            self._handled_calls.add(item["call_id"])
        await self._ws.send(
            json.dumps(
                {
                    "type": "conversation.item.create",
                    "event_id": "event_tool_result",
                    "items": [
                        {
                            "type": "message",
                            "role": "tool",
                            "call_id": item["call_id"],
                            "content": [{"type": "input_text", "text": "ok"}],
                        }
                        for item in fresh
                    ],
                },
                ensure_ascii=False,
            )
        )

    def result(self) -> dict[str, Any]:
        def after_asr(value: float) -> float | None:
            if not value or not self.t_completed:
                return None
            return round((value - self.t_completed) * 1000.0, 1)

        formal = after_asr(self.t_first_audio)
        stall_ms, gap_max_ms = audio_continuity(self.audio_arrivals)
        out = {
            "transcript_chars": self.transcript_chars,
            "tool_hops": self.tool_hops,
            "audio_frames": len(self.audio_arrivals),
            "audio_s": round(len(self.audio_arrivals) * AUDIO_FRAME_MS / 1000.0, 2),
            "audio_stall_ms": stall_ms,
            "audio_gap_max_ms": gap_max_ms,
            "asr_final_from_speech_ms": round(
                (self.t_completed - self.t_speech_end) * 1000.0, 1
            )
            if self.t_completed and self.t_speech_end
            else None,
            "first_text_after_asr_ms": after_asr(self.t_first_text),
            "first_audio_after_asr_ms": formal,
            "total_ms": round((self.t_done - self.t_speech_end) * 1000.0, 1)
            if self.t_done and self.t_speech_end
            else None,
            "response_id": self.response_id,
        }
        # Phase 4: hop-0 fields (first response; never reset by tool hops)
        out.update(hop0_fields(self.timed, self.t_completed, self.t_speech_end))
        return out


async def send_utterance(ws: Any, pcm: bytes) -> float:
    """20 ms real-time frames, then 800 ms of silence; returns the last speech frame's send time."""
    start = time.perf_counter()
    last_speech = start
    for offset in range(0, len(pcm) - 639, 640):
        frame = pcm[offset : offset + 640]
        await ws.send(
            json.dumps(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(frame).decode("ascii"),
                }
            )
        )
        now = time.perf_counter()
        if max(abs(value) for value in array.array("h", frame)) > 500:
            last_speech = now
        await asyncio.sleep(0.02)
    # 800 ms trailing silence: 500 ms endpoint plus margin.
    for _ in range(40):
        await ws.send(
            json.dumps(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(b"\x00" * 640).decode("ascii"),
                }
            )
        )
        await asyncio.sleep(0.02)
    return last_speech


async def run_turn(ws: Any, pcm: bytes, timeout: float, endpoint_ms: int) -> dict[str, Any]:
    recorder = TurnRecorder()
    recorder._ws = ws
    reader = asyncio.create_task(recorder.read_loop())
    try:
        recorder.t_speech_end = await send_utterance(ws, pcm)
        await asyncio.wait_for(recorder.done.wait(), timeout=timeout)
        if recorder.transcription_failed:
            raise RuntimeError("transcription.failed (empty/short ASR)")
        if recorder.error:
            raise RuntimeError(f"gateway error: {recorder.error}")
        if not recorder.t_completed:
            raise RuntimeError("no transcription.completed")
        result = recorder.result()
        if result["asr_final_from_speech_ms"] is not None:
            result["asr_after_endpoint_est_ms"] = round(
                max(0.0, result["asr_final_from_speech_ms"] - endpoint_ms), 1
            )
        return result
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)


async def run_cancel(ws: Any, index: int, timeout: float) -> dict[str, Any]:
    text = f"这是第{index}次打断测试，我故意说一句比较长的话，让正式音频有机会开始播放之后再取消。"
    speech_id = f"cancel_{index}"
    split = len(text) // 2
    start = time.perf_counter()
    await ws.send(
        json.dumps(
            {
                "type": "speech_text_buffer.append",
                "speech_id": speech_id,
                "text": text[:split],
            },
            ensure_ascii=False,
        )
    )
    await ws.send(
        json.dumps(
            {
                "type": "speech_text_buffer.commit",
                "speech_id": speech_id,
                "text": text[split:],
            },
            ensure_ascii=False,
        )
    )

    started_at = 0.0
    canceled_at = 0.0
    response_id = ""
    stale = 0
    events: list[dict[str, Any]] = []
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=max(0.1, deadline - time.perf_counter()))
        except asyncio.TimeoutError:
            break
        event = json.loads(raw)
        events.append(event)
        now = time.perf_counter()
        if event.get("type") == "response.output_audio.started" and not started_at:
            started_at = now
            response_id = event.get("response_id", "")
            await ws.send(json.dumps({"type": "response.cancel"}))
        elif event.get("type") == "response.canceled" and started_at:
            canceled_at = now
            break
    if not started_at or not canceled_at:
        return {"ok": False, "reason": "audio/canceled timeout"}
    index_canceled = next(
        (
            i
            for i, event in enumerate(events)
            if event.get("type") == "response.canceled"
            and event.get("response_id") == response_id
        ),
        -1,
    )
    if index_canceled >= 0:
        await asyncio.sleep(0.6)
        # Drain late frames so stale audio has a chance to appear.
        try:
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=0.05)
                event = json.loads(raw)
                events.append(event)
                if (
                    event.get("type") == "response.output_audio.delta"
                    and event.get("response_id") == response_id
                ):
                    stale += 1
        except asyncio.TimeoutError:
            pass
    return {
        "ok": stale == 0,
        "cancel_ms": round((canceled_at - started_at) * 1000.0, 1),
        "stale_audio_after_cancel": stale,
        "response_id": response_id,
    }


async def run_voice_cancel(ws: Any, pcm: bytes, timeout: float) -> dict[str, Any]:
    """Plan §8.8 voice-turn cancel: a voice turn whose hop 0 gets response.cancel at its first
    output_audio.started (in arm B usually P's, in arm A the reply's first audio).  Records cancel_ms and
    stale frames (audio deltas of that response after canceled, over a 0.6 s drain)."""
    state: dict[str, Any] = {"t_completed": 0.0, "started_at": 0.0, "canceled_at": 0.0, "response_id": "", "stale": 0, "status": None}
    finished = asyncio.Event()

    async def reader() -> None:
        try:
            async for raw in ws:
                now = time.perf_counter()
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                kind = event.get("type", "")
                rid = event.get("response_id")
                if kind == "conversation.item.input_audio_transcription.completed":
                    state["t_completed"] = now
                elif kind == "conversation.item.input_audio_transcription.failed":
                    state["status"] = "transcription.failed"
                    finished.set()
                elif kind == "response.output_audio.started" and state["t_completed"] and not state["started_at"]:
                    state["started_at"] = now
                    state["response_id"] = rid or ""
                    await ws.send(json.dumps({"type": "response.cancel"}))
                elif kind == "response.canceled" and state["started_at"] and rid == state["response_id"]:
                    state["canceled_at"] = state["canceled_at"] or now
                    state["status"] = "canceled"
                    finished.set()
                elif kind == "response.done" and state["t_completed"] and not state["started_at"]:
                    state["status"] = f"done before audio: {event.get('status')}"
                    finished.set()
                elif kind == "response.output_audio.delta" and state["canceled_at"] and rid == state["response_id"]:
                    state["stale"] += 1
                elif kind == "error":
                    state["status"] = "error"
                    finished.set()
        except Exception:
            finished.set()

    task = asyncio.create_task(reader())
    try:
        await send_utterance(ws, pcm)
        try:
            await asyncio.wait_for(finished.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            state["status"] = state["status"] or "timeout"
        if state["canceled_at"]:
            await asyncio.sleep(0.6)  # drain: stale frames have a chance to appear
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    ok = bool(state["canceled_at"]) and state["stale"] == 0
    return {
        "ok": ok,
        "status": state["status"],
        "cancel_ms": round((state["canceled_at"] - state["started_at"]) * 1000.0, 1) if state["canceled_at"] else None,
        "stale_audio_after_cancel": state["stale"],
        "response_id": state["response_id"],
        "audio_started_after_asr_ms": round((state["started_at"] - state["t_completed"]) * 1000.0, 1)
        if state["started_at"] and state["t_completed"]
        else None,
    }


def scrape_metrics(url: str | None, server_log: str | None) -> dict[str, Any]:
    """One /metrics scrape, then the server log's byte size (the G-M window bound, contract §9.1)."""
    info: dict[str, Any] = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "series": None, "error": None, "log_offset": None}
    if url:
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                info["series"] = parse_metrics(response.read().decode("utf-8", errors="replace"))
        except Exception as exc:  # noqa: BLE001 - recorded, the run goes on
            info["error"] = f"{type(exc).__name__}: {exc}"
    if server_log:
        try:
            info["log_offset"] = os.path.getsize(server_log)
        except OSError as exc:
            info["error"] = (info["error"] or "") + f" log: {type(exc).__name__}"
    return info


def resolve_wavs(wav_args: list[str], max_speech_ms: int) -> list[tuple[str, bytes]]:
    wavs: list[tuple[str, bytes]] = []
    for item in wav_args:
        path = Path(item)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            print(f"missing wav: {path}", file=sys.stderr)
            continue
        pcm, _ = read_wav(path)
        pcm = limit_speech(pcm, max_speech_ms)
        wavs.append((f"{path.name}@{len(pcm) // 32}ms", pcm))
    return wavs


def resend_plan(report_path: str, wavs: list[tuple[str, bytes]]) -> tuple[list[tuple[int, str, bytes]], list[str]]:
    """The turns of an earlier report to re-send (plan §8.8 429 rule): (original turn, wav label, pcm)."""
    prev = json.loads(Path(report_path).read_text(encoding="utf-8"))
    by_name = {name.split("@")[0]: (name, pcm) for name, pcm in wavs}
    plan: list[tuple[int, str, bytes]] = []
    missing: list[str] = []
    for turn in prev.get("turns", []):
        if not turn.get("resend_candidate"):
            continue
        base = str(turn.get("wav", "")).split("@")[0]
        if base in by_name:
            plan.append((int(turn.get("turn", 0)), by_name[base][0], by_name[base][1]))
        else:
            missing.append(base)
    return plan, missing


def finish_report(report: dict[str, Any], slog: ServerLog | None, g_ms: float | None) -> None:
    """Join, attribution, the Phase 4 summary and G-M (live run and --analyze)."""
    turns = report.get("turns", [])
    analyze_turns(turns, slog, g_ms)
    if slog is not None:
        phrase_tallies(turns)
    cancels = report.get("voice_cancels", [])
    join_voice_cancels(cancels, slog)
    report.setdefault("summary", {})["p4"] = p4_summary(turns, slog, g_ms, cancels)
    # Whole-file llm line counts: the only stream evidence an arm-A (or Phase 3) log has, with no hop chat anchor.
    report["summary"]["p4"]["llm_log"] = slog.llm_summary() if slog is not None else None
    m_start, m_end = report.get("metrics_start"), report.get("metrics_end")
    report["metrics_delta"] = metrics_delta(m_start, m_end)
    gm: dict[str, Any] = {"available": False, "reason": "no --server-log"}
    if slog is not None:
        scrapes = report.get("metrics_scrapes") or {}
        lo = (scrapes.get("start") or {}).get("log_offset")
        hi = (scrapes.get("end") or {}).get("log_offset")
        if lo is None or hi is None:
            gm = {"available": False, "reason": "no log byte offsets at the scrapes"}
        else:
            window = slog.window(lo, hi)
            gm = gm_compare(m_start, m_end, gm_log_counts(window))
            gm["window_bytes"] = [lo, hi]
            gm["llm_log_window"] = window.llm_summary()
    report["gm"] = gm
    report["summary"]["p4"]["gm_equal"] = gm.get("equal") if gm.get("available") else None


async def run(args: argparse.Namespace) -> int:
    if websockets is None:
        print("the live bench needs the websockets package", file=sys.stderr)
        return 2
    token = args.token or os.environ.get("ECHOBRIDGE_TOKEN", "")
    if not token and DEFAULT_TOKEN_FILE.exists():
        token = DEFAULT_TOKEN_FILE.read_text(encoding="utf-8").strip()
    if not token:
        print("token missing: --token, ECHOBRIDGE_TOKEN, or var/dev-token", file=sys.stderr)
        return 2

    wavs = resolve_wavs(args.wav or DEFAULT_WAVS, args.max_speech_ms)
    if not wavs:
        print("no input wavs", file=sys.stderr)
        return 2
    schedule: list[tuple[int | None, str, bytes]] = []
    resend_missing: list[str] = []
    if args.resend:
        plan, resend_missing = resend_plan(args.resend, wavs)
        schedule = [(orig, name, pcm) for orig, name, pcm in plan]
        if resend_missing:
            print(f"resend: wavs not in this run's list: {resend_missing}", file=sys.stderr)
        print(f"resend of {args.resend}: {len(schedule)} turn(s)")
    else:
        schedule = [(None, *wavs[index % len(wavs)]) for index in range(args.turns)]

    url = args.url
    url += ("&" if "?" in url else "?") + "device_id=bench-pc"
    headers = {"Authorization": f"Bearer {token}", "X-Device-Id": "bench-pc"}
    turns: list[dict[str, Any]] = []
    greeting: dict[str, Any] = {}
    cancellations: list[dict[str, Any]] = []
    voice_cancels: list[dict[str, Any]] = []
    metrics_url = None if args.no_metrics else (args.metrics_url or metrics_url_for(args.url))
    scrape_start = scrape_metrics(metrics_url, args.server_log)

    print(f"connecting {args.url} · {len(wavs)} wavs · {len(schedule)} turns")
    async with websockets.connect(
        url,
        additional_headers=headers,
        subprotocols=["echobridge"],
        open_timeout=5,
        close_timeout=2,
    ) as ws:
        await ws.send(json.dumps(session_create(), ensure_ascii=False))
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=5)
            event = json.loads(raw)
            if event.get("type") == "session.created":
                print(f"session: {event.get('session', {}).get('id')}")
                break
            if event.get("type") == "error":
                raise RuntimeError(event)

        # Greeting: same split append/commit shape as the app.
        greet_start = time.perf_counter()
        text = "你来啦，我在呢。"
        split = len(text) // 2
        await ws.send(
            json.dumps(
                {
                    "type": "speech_text_buffer.append",
                    "speech_id": "bench_greet",
                    "text": text[:split],
                },
                ensure_ascii=False,
            )
        )
        commit_at = time.perf_counter()
        await ws.send(
            json.dumps(
                {
                    "type": "speech_text_buffer.commit",
                    "speech_id": "bench_greet",
                    "text": text[split:],
                },
                ensure_ascii=False,
            )
        )
        greet_audio = 0.0
        greet_done = 0.0
        greet_rid = ""
        deadline = time.perf_counter() + 15
        while time.perf_counter() < deadline:
            raw = await asyncio.wait_for(ws.recv(), timeout=5)
            event = json.loads(raw)
            now = time.perf_counter()
            if event.get("type") in (
                "response.output_audio.started",
                "response.output_audio.delta",
            ):
                greet_audio = greet_audio or now
                greet_rid = greet_rid or event.get("response_id", "")
            if event.get("type") == "response.done":
                greet_done = now
                break
        greeting = {
            "first_audio_after_commit_ms": round((greet_audio - commit_at) * 1000.0, 1)
            if greet_audio
            else None,
            "total_ms": round((greet_done - greet_start) * 1000.0, 1)
            if greet_done
            else None,
            "response_id": greet_rid,
        }
        print(f"greeting: first_audio={greeting['first_audio_after_commit_ms']} ms")

        for index, (orig, name, pcm) in enumerate(schedule):
            try:
                result = await asyncio.wait_for(
                    run_turn(ws, pcm, args.timeout, args.endpoint_ms),
                    timeout=args.timeout + 15,
                )
                result.update({"turn": index + 1, "wav": name})
                if orig is not None:
                    result.update({"resend_of": args.resend, "resend_of_turn": orig})
                turns.append(result)
                print(
                    f"{index + 1:02d}/{len(schedule)} {name} "
                    f"asr={result['asr_final_from_speech_ms']} ms "
                    f"formal={result['first_audio_after_asr_ms']} ms "
                    f"hop0_audio={result.get('hop0_first_audio_after_asr_ms')} ms "
                    f"audible={result.get('first_audible_after_asr_ms')} ms "
                    f"status={result.get('hop0_status')} "
                    f"total={result['total_ms']} ms"
                )
            except Exception as exc:
                failed = {"turn": index + 1, "wav": name, "error": f"{type(exc).__name__}: {exc}"}
                if orig is not None:
                    failed.update({"resend_of": args.resend, "resend_of_turn": orig})
                turns.append(failed)
                print(f"{index + 1:02d}/{len(schedule)} ERROR {type(exc).__name__}: {exc}")
            await asyncio.sleep(args.pause)

        for cancel_index in range(1, args.cancel_samples + 1):
            try:
                result = await run_cancel(ws, cancel_index, args.timeout)
            except Exception as exc:
                result = {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
            cancellations.append(result)
            print(f"cancel {cancel_index}: {result}")
            await asyncio.sleep(0.3)

        for vc_index in range(args.voice_cancels):
            name, pcm = wavs[(len(schedule) + vc_index) % len(wavs)]
            try:
                result = await asyncio.wait_for(run_voice_cancel(ws, pcm, args.timeout), timeout=args.timeout + 15)
            except Exception as exc:
                result = {"ok": False, "status": f"{type(exc).__name__}: {exc}"}
            result.update({"index": vc_index + 1, "wav": name})
            voice_cancels.append(result)
            print(f"voice cancel {vc_index + 1}: {result}")
            await asyncio.sleep(max(args.pause, 0.5))

        await ws.send(json.dumps({"type": "session.close", "event_id": "event_close"}))
        try:
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=2)
                if json.loads(raw).get("type") == "session.closed":
                    break
        except (asyncio.TimeoutError, websockets.exceptions.ConnectionClosed):
            pass

    scrape_end = scrape_metrics(metrics_url, args.server_log)
    ok_turns = [turn for turn in turns if "error" not in turn]
    summary = {
        "turns_requested": len(schedule),
        "turns_ok": len(ok_turns),
        "turns_failed": len(turns) - len(ok_turns),
        "asr_final_from_speech_ms": stats(
            [turn.get("asr_final_from_speech_ms") for turn in ok_turns]
        ),
        "asr_after_endpoint_est_ms": stats(
            [turn.get("asr_after_endpoint_est_ms") for turn in ok_turns]
        ),
        "first_text_after_asr_ms": stats(
            [turn.get("first_text_after_asr_ms") for turn in ok_turns]
        ),
        "first_audio_after_asr_ms": stats(
            [turn.get("first_audio_after_asr_ms") for turn in ok_turns]
        ),
        "total_ms": stats([turn.get("total_ms") for turn in ok_turns]),
        "audio_stall_ms": stats([turn.get("audio_stall_ms") for turn in ok_turns]),
        "audio_gap_max_ms": stats(
            [turn.get("audio_gap_max_ms") for turn in ok_turns]
        ),
        "audio_s": stats([turn.get("audio_s") for turn in ok_turns]),
        "endpoint_to_formal_audio_ms": stats(
            [
                turn["asr_after_endpoint_est_ms"] + turn["first_audio_after_asr_ms"]
                for turn in ok_turns
                if turn.get("asr_after_endpoint_est_ms") is not None
                and turn.get("first_audio_after_asr_ms") is not None
            ]
        ),
        "speech_end_to_formal_audio_ms": stats(
            [
                turn["asr_final_from_speech_ms"] + turn["first_audio_after_asr_ms"]
                for turn in ok_turns
                if turn.get("asr_final_from_speech_ms") is not None
                and turn.get("first_audio_after_asr_ms") is not None
            ]
        ),
        "greeting": greeting,
        "cancellations": cancellations,
    }
    report: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "url": args.url,
        "bench_version": BENCH_VERSION,
        "turns": turns,
        "summary": summary,
        "voice_cancels": voice_cancels,
        "metrics_url": metrics_url,
        "metrics_start": scrape_start.get("series"),
        "metrics_end": scrape_end.get("series"),
        "metrics_scrapes": {
            "start": {k: v for k, v in scrape_start.items() if k != "series"},
            "end": {k: v for k, v in scrape_end.items() if k != "series"},
        },
        "server_log": {"path": args.server_log} if args.server_log else None,
        "resend_of": args.resend,
        "resend_missing_wavs": resend_missing or None,
        "g_ms": args.g,
    }
    slog = None
    if args.server_log:
        try:
            slog = ServerLog.read(args.server_log)
        except OSError as exc:
            report["server_log"]["error"] = f"{type(exc).__name__}: {exc}"
    finish_report(report, slog, args.g)
    report = strip_private(report)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["turns_failed"] == 0 else 1


def analyze(args: argparse.Namespace) -> int:
    """A10: re-run the join and the attribution offline on a saved report (no gateway)."""
    report = json.loads(Path(args.analyze).read_text(encoding="utf-8"))
    slog = ServerLog.read(args.server_log) if args.server_log else None
    finish_report(report, slog, args.g)
    report["analysis"] = {
        "analyzed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_report": args.analyze,
        "server_log": args.server_log,
        "g_ms": args.g,
        "bench_version": BENCH_VERSION,
        "turns_not_analyzable": [t.get("turn") for t in report.get("turns", []) if t.get("analyzable") is False],
    }
    report = strip_private(report)
    out = Path(args.out) if args.out != DEFAULT_OUT else Path(args.analyze).with_suffix(".analyzed.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    print(json.dumps(report["summary"].get("p4", {}), ensure_ascii=False, indent=2)[:6000])
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="ws://127.0.0.1:18787/echobridge/ws")
    parser.add_argument("--token", default="")
    parser.add_argument("--turns", type=int, default=30)
    parser.add_argument("--wav", action="append", default=[])
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--timeout", type=float, default=35.0)
    parser.add_argument("--pause", type=float, default=0.3)
    parser.add_argument("--endpoint-ms", type=int, default=500)
    parser.add_argument("--max-speech-ms", type=int, default=4000)
    parser.add_argument("--cancel-samples", type=int, default=5)
    # Phase 4 (contract §10)
    parser.add_argument("--server-log", default=None, help="the server's log file: join preempt/hop lines, G-M")
    parser.add_argument("--g", type=float, default=None, help="G in ms: silent spans >= G with the five classes")
    parser.add_argument("--calibrate-g", nargs="+", metavar="REPORT", default=None,
                        help="print G from arm-A reports (p99 of the span measure, rounded up to 50, floor 300)")
    parser.add_argument("--g-min-span-ms", type=float, default=G_MIN_SPAN_MS,
                        help="--calibrate-g population: silent spans of at least this length (default one frame)")
    parser.add_argument("--analyze", default=None, metavar="REPORT", help="re-run the join/attribution offline")
    parser.add_argument("--voice-cancels", type=int, default=0, help="voice turns cancelled at hop 0's audio.started")
    parser.add_argument("--resend", default=None, metavar="REPORT", help="re-send REPORT's 429-failed turns only")
    parser.add_argument("--metrics-url", default=None, help="default: /metrics on --url's host")
    parser.add_argument("--no-metrics", action="store_true", help="skip the /metrics scrapes")
    args = parser.parse_args()
    if args.calibrate_g:
        reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.calibrate_g]
        result = calibrate_g(reports, args.g_min_span_ms)
        result["reports"] = args.calibrate_g
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result["completed_turns"] else 1)
    if args.analyze:
        raise SystemExit(analyze(args))
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
