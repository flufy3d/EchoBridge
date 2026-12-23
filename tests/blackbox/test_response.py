"""Response lifecycle, greeting and spoken-output contract (black box).

Everything here is observed on the WebSocket (and in the requests the fake LLM
records).  The rules frozen:

* a voice turn streams ``output_text.delta`` (concatenation == LLM content,
  verbatim), ``output_audio.started`` before the first audio delta, audio
  deltas of exactly 960 bytes (20 ms of 24 kHz mono PCM16) paced in real time,
  then ``output_audio.done`` -> ``output_text.done`` -> ``response.done``;
* every response-scoped event carries the same non-empty ``response_id`` and a
  response has at most one terminal event, the last one;
* ``response.done`` statuses: ``completed``, ``empty`` (no content), ``failed``
  with ``reason: llm_error`` (LLM failure) or ``reason: tts_unavailable`` (TTS
  failure: the whole reply text still arrives in ``output_text.done``, there is
  no audio, and a greeting ends the same way without text);
* recoverable failures never produce ``error`` and never close the socket;
  ``response.backchannel`` is never emitted, even for a slow LLM;
* ``speech_text_buffer.append/commit`` merges per ``speech_id`` into an
  audio-only greeting response; an empty merge does nothing; a commit cancels an
  active response first;
* the fixed greeting starts within 300 ms in every session, and so does a text
  that was just spoken when it is spoken again; both times it is speech of the
  same length.  (Not frozen: byte-identical PCM, i.e. how it is cached.)
* spoken output is speech of the spoken text's length (``assert_speech_like``),
  and a reply's audio played back into the ASR gives the reply text again;
* spoken output is streamed by clause/sentence (it does not wait for the LLM
  stream to end); a reply with nothing speakable (emoji/markdown only) has text
  but no audio.

Catalogue ids covered: response-event-vocabulary, response-terminal-exactly-once,
response-turn-llm-request, response-event-order, response-text-delta-content,
response-audio-format, response-audio-pacing, response-audio-absent,
response-empty-status, response-llm-failure, response-tts-failure,
greeting-speech-text-buffer, greeting-event-order, greeting-tts-failure,
greeting-pinned-cache and tts-lru-cache (their client-visible part: prompt,
consistent audio), tts-chunking-first, tts-chunking-subsequent, tts-clean,
android-error-is-fatal, backchannel-absent-in-rewrite.

Not covered: response-tts-failure-with-tools (test_context.py runs the tool
round trip under a failing TTS); response-text-gated-by-tts (an implementation
limitation, not a contract).
"""

from __future__ import annotations

import array
import base64
import difflib
import re
import statistics
from dataclasses import dataclass
from typing import Any

import pytest

from .harness import (
    MIXED_SETTINGS,
    AudioStats,
    Event,
    Reply,
    Ws,
    assert_speech_like,
    load_pcm16k,
    response_events,
)

QUESTION = "blackbox-audio/question.wav"  # "你好呀，今天过得怎么样？"
WEATHER = "blackbox-audio/weather.wav"  # "明天北京的天气怎么样？"

ASR_COMPLETED = "conversation.item.input_audio_transcription.completed"
TEXT_DELTA = "response.output_text.delta"
TEXT_DONE = "response.output_text.done"
AUDIO_STARTED = "response.output_audio.started"
AUDIO_DELTA = "response.output_audio.delta"
AUDIO_DONE = "response.output_audio.done"
TOOL_CALLS = "response.function_call_arguments.done"
RESPONSE_DONE = "response.done"
RESPONSE_CANCELED = "response.canceled"
BACKCHANNEL = "response.backchannel"
TERMINAL = (RESPONSE_DONE, RESPONSE_CANCELED)

# Every downstream event type a client may see.  response.backchannel is
# deliberately absent: the rewrite must never emit it.
VOCABULARY = {
    "session.created",
    "session.updated",
    "session.closed",
    "conversation.item.input_audio_transcription.started",
    "conversation.item.input_audio_transcription.delta",
    ASR_COMPLETED,
    "conversation.item.input_audio_transcription.failed",
    TEXT_DELTA,
    TEXT_DONE,
    AUDIO_STARTED,
    AUDIO_DELTA,
    AUDIO_DONE,
    TOOL_CALLS,
    RESPONSE_DONE,
    RESPONSE_CANCELED,
    "error",
}
RESPONSE_SCOPED = {TEXT_DELTA, TEXT_DONE, AUDIO_STARTED, AUDIO_DELTA, AUDIO_DONE, TOOL_CALLS, RESPONSE_DONE, RESPONSE_CANCELED}
DONE_STATUSES = {"completed", "empty", "failed", "tool_calls", "stopped"}

FRAME_BYTES = 960  # 20 ms @ 24 kHz mono PCM16
FRAME_S = 0.020
# A paced stream may run at most one frame ahead of real time.  On top of that
# allow for a stall of the receiving test process (other suites share the
# machine): a stalled reader sees the backlog arrive in a burst.  A sender
# that bursts or runs even 10 % fast still fails on any clip of a few seconds.
PACING_SLACK_S = FRAME_S + 0.230

GREETING = "你来啦，我在呢。"  # the app's fixed greeting

# The same text spoken twice in the same voice: the longer speech span (first
# to last voiced frame) is at most this many times the shorter.  A cache
# replays the clip exactly; a sampling TTS without a cache varies.  Measured
# 2026-12-18 with 22 uncached Qwen3-TTS syntheses per text (voice mingyue_v1):
# "你来啦，我在呢。" span 1.20-1.62 s (1.35x), "今天也要开开心心的哦。"
# 1.50-1.88 s (1.25x); whole-clip duration varies more (up to 1.42x) because
# of the lead-in silence, so it is not compared.  A clip cut in half, or a
# clip of a text half or twice as long, is 2x off.
SAME_TEXT_SPAN_RATIO_MAX = 1.6

# Round trip: a reply's audio played into the ASR must give back the reply
# text with at least this similarity (punctuation and spaces ignored).
ROUND_TRIP_MIN_RATIO = 0.7


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


@dataclass
class Turn:
    transcript: str
    rid: str
    end: Event
    events: list[Event]


def of(events: list[Event], type_: str) -> list[Event]:
    return [e for e in events if e.type == type_]


def text_of(events: list[Event]) -> str:
    return "".join(str(e.data.get("delta", "")) for e in of(events, TEXT_DELTA))


def pcm_of(events: list[Event]) -> bytes:
    return b"".join(base64.b64decode(e.data["delta"]) for e in of(events, AUDIO_DELTA))


def time_text_passes(events: list[Event], n_chars: int) -> float:
    """Arrival time of the first text delta that takes the text beyond ``n_chars``."""
    acc = 0
    for e in of(events, TEXT_DELTA):
        acc += len(str(e.data.get("delta", "")))
        if acc > n_chars:
            return e.t
    raise AssertionError(f"text never got beyond {n_chars} chars: {text_of(events)!r}")


def message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


async def voice_turn(ws: Ws, audio: str = QUESTION, *, timeout: float = 60.0) -> Turn:
    """Speak one utterance and wait for its response to end."""
    n = ws.index()
    await ws.say(load_pcm16k(audio))
    asr = await ws.wait_for(ASR_COMPLETED, after=n, timeout=30)
    end = await ws.wait_done(after=n, timeout=timeout)
    rid = end.data.get("response_id")
    assert isinstance(rid, str) and rid, end.data
    # The response starts only after the final transcript.
    first = next(i for i, e in enumerate(ws.events) if e.data.get("response_id") == rid)
    assert first > ws.events.index(asr), "response events before the final transcript"
    return Turn(str(asr.data.get("transcript", "")), rid, end, response_events(ws, rid))


async def speech_commit(ws: Ws, speech_id: str, text: str | None = None) -> float:
    event: dict[str, Any] = {"type": "speech_text_buffer.commit", "event_id": f"bb_commit_{speech_id}", "speech_id": speech_id}
    if text is not None:
        event["text"] = text
    return await ws.send(event)


async def speech_append(ws: Ws, speech_id: str, text: str) -> float:
    return await ws.send(
        {"type": "speech_text_buffer.append", "event_id": f"bb_append_{speech_id}", "speech_id": speech_id, "text": text}
    )


async def greeting(ws: Ws, speech_id: str, text: str | None = None, *, timeout: float = 30.0) -> tuple[float, Turn]:
    """Commit a greeting (after any appends already sent); wait for its end."""
    n = ws.index()
    t = await speech_commit(ws, speech_id, text)
    end = await ws.wait_done(after=n, timeout=timeout)
    rid = end.data.get("response_id")
    assert isinstance(rid, str) and rid, end.data
    return t, Turn("", rid, end, response_events(ws, rid))


def assert_same_speech_length(first: AudioStats, second: AudioStats) -> None:
    """Two clips of the same text are speech of about the same length."""
    ratio = max(first.speech_s, second.speech_s) / min(first.speech_s, second.speech_s)
    assert ratio <= SAME_TEXT_SPAN_RATIO_MAX, (
        f"same text, speech {first.speech_s:.2f} s then {second.speech_s:.2f} s ({ratio:.2f}x)"
    )


def pcm24k_to_16k(pcm: bytes) -> bytes:
    """Linear resample of s16le mono from 24 kHz (output) to 16 kHz (input)."""
    src = array.array("h", pcm[: len(pcm) - len(pcm) % 2])
    n = len(src) * 2 // 3
    out = array.array("h", [0]) * n
    for i in range(n):
        x = i * 1.5
        j = int(x)
        a = src[j]
        b = src[j + 1] if j + 1 < len(src) else a
        out[i] = int(a + (b - a) * (x - j))
    return out.tobytes()


def squeeze_pauses(pcm16k: bytes, keep_ms: int = 100, rel: float = 0.02) -> bytes:
    """Shorten every quiet stretch of 16 kHz PCM16 to ``keep_ms`` at each end.

    A reply spoken clause by clause has pauses between the clauses (TTS lead-in
    and tail silence) that a VAD would take for the end of the utterance; the
    round trip wants the whole reply as one utterance.  Frames below ``rel`` of
    the loudest 20 ms frame's RMS count as quiet."""
    samples = array.array("h", pcm16k)
    step = 320  # 20 ms
    frames = [samples[i : i + step] for i in range(0, len(samples), step)]
    rms = [(sum(s * s for s in f) / len(f)) ** 0.5 for f in frames]
    on = rel * max(rms, default=0.0)
    keep = keep_ms // 20
    out = array.array("h")
    i = 0
    while i < len(frames):
        if rms[i] >= on:
            out.extend(frames[i])
            i += 1
            continue
        j = i
        while j < len(frames) and rms[j] < on:
            j += 1
        run = frames[i:j]
        for f in run if len(run) <= 2 * keep else run[:keep] + run[-keep:]:
            out.extend(f)
        i = j
    return out.tobytes()


def norm(text: str) -> str:
    """Drop whitespace and punctuation (ASCII and CJK) for transcript compares."""
    return re.sub(r"[\s\W_]+", "", text or "")


def similar(transcript: str, expected: str) -> float:
    """Similarity of two texts with whitespace and punctuation dropped."""
    return difflib.SequenceMatcher(None, norm(transcript), norm(expected)).ratio()


async def hear(gateway: Any, fake_llm: Any, pcm24k: bytes) -> str:
    """Play output audio (24 kHz) into a fresh session as one utterance and
    return its transcript (the turn is answered and checked too).  Clause
    pauses are shortened so that the VAD does not end the turn between
    clauses.  The caller's session must be closed first: the gateway serves
    one session at a time.  Resets the fake LLM."""
    fake_llm.reset(Reply(text="我听到了。"))
    listener = await Ws.connect(gateway)
    try:
        await listener.session_create()
        n = listener.index()
        await listener.say(squeeze_pauses(pcm24k_to_16k(pcm24k)))
        heard = await listener.wait_for(ASR_COMPLETED, after=n, timeout=30)
        await listener.wait_done(after=n, timeout=60)
        await check_protocol(listener)
        return str(heard.data.get("transcript", ""))
    finally:
        await listener.close()


def assert_real_time(deltas: list[Event]) -> None:
    """Frames i..j-1 (``(j-i) * 20 ms`` of audio) never arrive faster than real
    time, give or take one frame plus receive jitter."""
    peak = None
    for k, e in enumerate(deltas):
        u = e.t - k * FRAME_S
        if peak is not None:
            lead = peak - u
            assert lead <= PACING_SLACK_S, (
                f"audio frame {k} of {len(deltas)} arrived {lead * 1000:.0f} ms ahead of real time"
            )
        peak = u if peak is None else max(peak, u)


def check_response(rid: str, evs: list[Event]) -> None:
    kinds = [e.type for e in evs]
    where = f"response {rid}: {kinds[:6]}...{kinds[-4:]}"
    terminals = [i for i, k in enumerate(kinds) if k in TERMINAL]
    assert len(terminals) <= 1, f"{where}: {len(terminals)} terminal events"
    if terminals:
        assert terminals[0] == len(kinds) - 1, f"{where}: events after the terminal event"
        end = evs[terminals[0]]
        if end.type == RESPONSE_DONE:
            assert end.data.get("status") in DONE_STATUSES, end.data
    audio = [i for i, k in enumerate(kinds) if k == AUDIO_DELTA]
    started = [i for i, k in enumerate(kinds) if k == AUDIO_STARTED]
    audio_done = [i for i, k in enumerate(kinds) if k == AUDIO_DONE]
    assert len(started) <= 1 and len(audio_done) <= 1, where
    if audio:
        assert started and started[0] < audio[0], f"{where}: audio delta before output_audio.started"
        assert evs[started[0]].data.get("format") == {"type": "pcm_s16le", "rate": 24000}, evs[started[0]].data
        if audio_done:
            assert audio_done[0] > audio[-1], f"{where}: audio delta after output_audio.done"
        sizes = {len(base64.b64decode(evs[i].data["delta"])) for i in audio}
        assert sizes == {FRAME_BYTES}, f"{where}: audio frame sizes {sizes}"
        assert_real_time([evs[i] for i in audio])
    elif terminals and evs[terminals[0]].type == RESPONSE_DONE:
        # A response that produced no PCM announces no audio either.
        assert not started and not audio_done, f"{where}: audio events without audio"
    text_deltas = [i for i, k in enumerate(kinds) if k == TEXT_DELTA]
    text_done = [i for i, k in enumerate(kinds) if k == TEXT_DONE]
    assert len(text_done) <= 1, where
    if text_done:
        assert all(i < text_done[0] for i in text_deltas), f"{where}: text delta after output_text.done"
        if audio_done:
            # The app commits the reply at text.done; it must follow the audio.
            assert audio_done[0] < text_done[0], f"{where}: output_text.done before output_audio.done"


async def check_protocol(ws: Ws, settle_s: float = 0.3) -> None:
    """Session-wide invariants: run at the end of every test."""
    await ws.quiet(settle_s)
    types = ws.types()
    unknown = sorted(set(types) - VOCABULARY)
    assert not unknown, f"unexpected downstream event types {unknown}"
    assert BACKCHANNEL not in types
    assert "error" not in types, [e.data for e in ws.of_type("error")]
    assert not ws.closed.is_set(), f"socket closed ({ws.close_code} {ws.close_reason})"
    by_rid: dict[str, list[Event]] = {}
    for e in ws.events:
        if e.type in RESPONSE_SCOPED:
            rid = e.data.get("response_id")
            assert isinstance(rid, str) and rid, f"{e.type} without response_id: {e.data}"
            by_rid.setdefault(rid, []).append(e)
    for rid, evs in by_rid.items():
        check_response(rid, evs)


# ---------------------------------------------------------------------------
# Normal voice turn
# ---------------------------------------------------------------------------


async def test_voice_turn_streams_text_then_paced_audio_then_done(session, fake_llm):
    """response-event-order, response-turn-llm-request, response-text-delta-content,
    response-audio-format, response-audio-pacing, response-terminal-exactly-once,
    response-event-vocabulary, android-error-is-fatal"""
    reply = "你好呀，今天过得很开心。我们一起聊聊天吧！"
    # Streamed over about a second, so that a request the gateway starts and
    # then drops (e.g. speculation on a pause) is still open when it is
    # dropped and shows as aborted.
    fake_llm.reset(Reply(text=reply, chunk_delay_s=0.1))

    turn = await voice_turn(session)

    assert turn.end.type == RESPONSE_DONE and turn.end.data.get("status") == "completed", turn.end.data
    kinds = [e.type for e in turn.events]
    assert "response.created" not in session.types()
    # Text: deltas concatenate to the LLM content; text.done repeats it.
    assert text_of(turn.events) == reply
    done_text = of(turn.events, TEXT_DONE)
    assert len(done_text) == 1 and done_text[0].data.get("text") == reply
    # Audio: one started before the first delta, at least half a second of it.
    assert kinds.count(AUDIO_STARTED) == 1 and kinds.count(AUDIO_DONE) == 1
    assert kinds.index(TEXT_DELTA) < kinds.index(AUDIO_STARTED) < kinds.index(AUDIO_DELTA)
    assert kinds.count(AUDIO_DELTA) >= 25
    # ... and it is speech of the reply's length, not silence or noise.
    assert_speech_like(pcm_of(turn.events), reply)
    # Close-out order: audio.done, text.done, response.done (last).
    assert kinds.index(AUDIO_DONE) < kinds.index(TEXT_DONE) < len(kinds) - 1
    assert kinds[-1] == RESPONSE_DONE
    # Playout: response.done does not come before the audio has been paced out.
    deltas = of(turn.events, AUDIO_DELTA)
    assert turn.end.t - deltas[0].t >= (len(deltas) - 1) * FRAME_S - PACING_SLACK_S

    # Exactly one streaming chat request with this utterance as its last user
    # message is answered to the end.  Requests the gateway dropped (aborted)
    # and requests for a partial transcript are invisible to the client and
    # not counted.
    await session.quiet(0.5)
    chats = fake_llm.chat_requests()
    served = [r for r in chats if r.last_user_text() == turn.transcript and not r.aborted]
    assert len(served) == 1, [(r.last_user_text(), r.aborted) for r in chats]
    assert served[0].completed
    assert served[0].body.get("stream") is True
    await check_protocol(session)


async def test_text_is_forwarded_verbatim_including_markdown_urls_and_emoji(session, fake_llm):
    """response-text-delta-content: TTS cleanup never touches the text channel."""
    reply = "**重点**：看 https://example.com/a 😀，好的！"
    fake_llm.reset(Reply(text=reply))

    turn = await voice_turn(session)

    assert turn.end.data.get("status") == "completed", turn.end.data
    assert text_of(turn.events) == reply
    assert [e.data.get("text") for e in of(turn.events, TEXT_DONE)] == [reply]
    # Not frozen: which parts are spoken (the URL may be dropped).  What is
    # spoken is speech.
    pcm = pcm_of(turn.events)
    if pcm:
        assert_speech_like(pcm)
    await check_protocol(session)


@pytest.mark.slow
async def test_reply_audio_speaks_the_reply_text(session, gateway, fake_llm):
    """response-audio-format (content): the reply's audio, played back into a
    fresh session, is transcribed as the reply text.  Catches audio of another
    text (stale cache entry, a canceled answer) and garbled synthesis."""
    reply = "小猫在窗台上晒太阳，看起来特别舒服。"
    fake_llm.reset(Reply(text=reply))

    turn = await voice_turn(session)

    assert turn.end.data.get("status") == "completed", turn.end.data
    pcm = pcm_of(turn.events)
    assert_speech_like(pcm, reply)
    await check_protocol(session)
    await session.close()

    # Played back as one utterance (clause pauses shortened so that the VAD
    # does not end the turn between clauses).
    fake_llm.reset(Reply(text="我听到了。"))
    listener = await Ws.connect(gateway)
    try:
        await listener.session_create()
        n = listener.index()
        await listener.say(squeeze_pauses(pcm24k_to_16k(pcm)))
        heard = await listener.wait_for(ASR_COMPLETED, after=n, timeout=30)
        transcript = str(heard.data.get("transcript", ""))
        ratio = similar(transcript, reply)
        assert ratio >= ROUND_TRIP_MIN_RATIO, f"reply {reply!r} was heard as {transcript!r} (ratio {ratio:.2f})"
        await listener.wait_done(after=n, timeout=60)
        await check_protocol(listener)
    finally:
        await listener.close()


# ---------------------------------------------------------------------------
# Greeting (speech_text_buffer)
# ---------------------------------------------------------------------------


async def test_greeting_is_audio_only_pcm16_frames_paced_in_real_time(session, fake_llm):
    """greeting-event-order, response-audio-format, response-audio-pacing"""
    await speech_append(session, "greet", "你来啦，")
    _, turn = await greeting(session, "greet", "我在呢。")

    kinds = [e.type for e in turn.events]
    n = len(kinds)
    assert turn.end.type == RESPONSE_DONE and turn.end.data.get("status") == "completed", turn.end.data
    # started, N x delta, done, response.done -- and nothing else (no text).
    assert kinds[0] == AUDIO_STARTED and kinds[-2:] == [AUDIO_DONE, RESPONSE_DONE], kinds[:3] + kinds[-3:]
    assert set(kinds[1:-2]) == {AUDIO_DELTA}
    assert turn.events[0].data.get("format") == {"type": "pcm_s16le", "rate": 24000}

    deltas = of(turn.events, AUDIO_DELTA)
    assert len(deltas) >= 25, n
    assert all(len(base64.b64decode(e.data["delta"])) == FRAME_BYTES for e in deltas)
    assert len(pcm_of(turn.events)) == FRAME_BYTES * len(deltas)
    assert_speech_like(pcm_of(turn.events), GREETING)
    # 20 ms cadence; all of this greeting's audio is ready at once, so the
    # whole clip takes its real duration -- no burst, no drag.
    gaps = [b.t - a.t for a, b in zip(deltas, deltas[1:])]
    assert 0.015 <= statistics.median(gaps) <= 0.025, statistics.median(gaps)
    span = deltas[-1].t - deltas[0].t
    nominal = (len(deltas) - 1) * FRAME_S
    assert nominal - PACING_SLACK_S <= span <= nominal * 1.1 + 0.15, (span, nominal)
    assert turn.end.t >= deltas[-1].t
    # A greeting never reaches the LLM.
    await check_protocol(session)
    assert fake_llm.chat_requests() == []
    assert RESPONSE_CANCELED not in session.types()


@pytest.mark.slow
async def test_greeting_merges_append_and_commit_per_speech_id(session, gateway, fake_llm):
    """greeting-speech-text-buffer: append + commit with one speech_id are spoken as
    one text; other speech_ids are separate buffers; a commit consumes its buffer;
    an empty merge does nothing.  The merged greeting is speech of about the
    length of the same text in one commit, and played back into the ASR it says
    each half once (PLAN §4.6 #7: no double read, no commit-only greeting)."""
    # Reference: the whole greeting in one commit.
    _, ref = await greeting(session, "ref", GREETING)
    ref_pcm = pcm_of(ref.events)
    assert ref_pcm
    ref_stats = assert_speech_like(ref_pcm, GREETING)

    # Split across append + commit, with another speech_id's append interleaved.
    other_text = "今天天气真好，我们出去玩吧。"
    await speech_append(session, "g1", "你来啦，")
    await speech_append(session, "other", other_text)
    _, merged = await greeting(session, "g1", "我在呢。")
    merged_pcm = pcm_of(merged.events)
    assert merged.end.data.get("status") == "completed", merged.end.data
    assert merged.rid != ref.rid
    merged_stats = assert_speech_like(merged_pcm, GREETING)
    # Speech spans, not whole-clip bytes: lead-in silence varies between
    # syntheses, and a cache is not part of the contract.  A commit-only
    # greeting ("我在呢。", span 0.54-0.64 s) is at least 1.66x off.
    assert_same_speech_length(ref_stats, merged_stats)

    # The g1 buffer was consumed: an empty commit for it does nothing, and so
    # does a whitespace-only commit with nothing appended.
    quiet = session.index()
    await speech_commit(session, "g1", "")
    await speech_commit(session, "never-appended", "   ")
    assert await session.quiet(1.5) == [], session.types()[quiet:]

    # The other speech_id kept its own text; a bare commit speaks it.
    _, other = await greeting(session, "other")
    assert other.end.data.get("status") == "completed", other.end.data
    assert len(of(other.events, AUDIO_DELTA)) >= 25
    assert_speech_like(pcm_of(other.events), other_text)
    assert other.rid not in (ref.rid, merged.rid)

    await check_protocol(session)
    assert not of(session.events, TEXT_DELTA) and not of(session.events, TEXT_DONE)
    assert RESPONSE_CANCELED not in session.types()
    assert fake_llm.chat_requests() == []
    await session.close()

    # Content: the merged greeting says both halves, and no more syllables
    # than the greeting has.  A double read of the appended half ("你来啦，
    # 你来啦，我在呢。", span 2.16-2.18 s) can stay within the span bound of a
    # long reference, but the ASR hears the extra syllables ("你来来啦我在呢",
    # "你来啦你来啦我在呢").  Measured 2026-12-18 on 44 uncached syntheses of
    # the greeting's words: always 来 and 在呢, never more than 6 characters;
    # 来啦 was heard as 来了/来来/来 in 7 of them and 我 was dropped once, so
    # neither 来啦 nor 我在呢 is required verbatim.  2026-12-23: 在呢 was heard
    # once as its near-homophone 在哪.
    heard = norm(await hear(gateway, fake_llm, merged_pcm))
    assert "来" in heard and re.search("在[呢哪]", heard) and len(heard) <= len(norm(GREETING)), (
        f"merged greeting {GREETING!r} was heard as {heard!r}"
    )


async def test_greeting_commit_cancels_the_active_response(session, fake_llm):
    """greeting-speech-text-buffer: a commit during a reply cancels it first."""
    fake_llm.reset(Reply(text="从前有一座山，山里有一座庙，庙里有个老和尚在给小和尚讲故事。故事讲的是什么呢？我们慢慢听。"))
    n = session.index()
    await session.say(load_pcm16k(QUESTION))
    started = await session.wait_for(AUDIO_STARTED, after=n, timeout=45)
    old = started.data["response_id"]

    m = session.index()
    await speech_commit(session, "greet", GREETING)
    canceled = await session.wait_for(RESPONSE_CANCELED, after=m, timeout=5)
    assert canceled.data.get("response_id") == old
    end = await session.wait_done(after=session.events.index(canceled) + 1, timeout=30)
    new = end.data.get("response_id")
    assert end.type == RESPONSE_DONE and end.data.get("status") == "completed", end.data
    assert new and new != old

    new_events = response_events(session, new)
    assert session.events.index(new_events[0]) > session.events.index(canceled)
    assert of(new_events, AUDIO_DELTA) and not of(new_events, TEXT_DELTA)
    # The greeting's audio is the greeting alone: none of the canceled
    # answer's audio is carried over into it.
    assert_speech_like(pcm_of(new_events), GREETING)
    await check_protocol(session)


async def test_fixed_greeting_is_instant_and_consistent_across_sessions(session, gateway):
    """greeting-pinned-cache (client-visible part): the fixed greeting's audio
    starts within 300 ms of the commit in every session, and it is the same
    speech each time.  Not frozen: byte-identical PCM (that depends on whether
    and how the engine caches)."""
    t1, first = await greeting(session, "greet", GREETING)
    d1 = of(first.events, AUDIO_DELTA)
    assert d1 and d1[0].t - t1 <= 0.3, f"first greeting audio after {(d1[0].t - t1) * 1000:.0f} ms"
    s1 = assert_speech_like(pcm_of(first.events), GREETING)
    await check_protocol(session)
    await session.close()

    second_ws = await Ws.connect(gateway)
    try:
        await second_ws.session_create()
        t2, second = await greeting(second_ws, "greet", GREETING)
        d2 = of(second.events, AUDIO_DELTA)
        assert d2 and d2[0].t - t2 <= 0.3, f"second greeting audio after {(d2[0].t - t2) * 1000:.0f} ms"
        s2 = assert_speech_like(pcm_of(second.events), GREETING)
        assert_same_speech_length(s1, s2)
        await check_protocol(second_ws)
    finally:
        await second_ws.close()


async def test_repeated_text_is_spoken_again_promptly(session):
    """tts-lru-cache (client-visible part): a text just spoken, spoken again in
    the same voice, starts within 300 ms and is the same speech.  Not frozen:
    byte-identical PCM."""
    text = "今天也要开开心心的哦。"
    _, first = await greeting(session, "a", text)
    s1 = assert_speech_like(pcm_of(first.events), text)
    t2, second = await greeting(session, "b", text)
    d2 = of(second.events, AUDIO_DELTA)
    assert d2 and d2[0].t - t2 <= 0.3, f"repeat audio after {(d2[0].t - t2) * 1000:.0f} ms"
    s2 = assert_speech_like(pcm_of(second.events), text)
    assert_same_speech_length(s1, s2)
    await check_protocol(session)


# ---------------------------------------------------------------------------
# Streaming speech (chunking / cleanup, observable effects only)
# ---------------------------------------------------------------------------


@pytest.mark.slow
async def test_first_clause_is_spoken_before_the_reply_finishes(session, fake_llm):
    """tts-chunking-first: audio starts at the first clause boundary instead of
    waiting for the rest of the LLM stream.  The clause (12 characters before
    its comma) is long enough for any sensible first-chunk rule."""
    first_clause = "好久不见啦我亲爱的老朋友，"
    second = "我们来聊聊天吧。"
    fake_llm.reset(Reply(chunks=[first_clause, second], chunk_delay_s=4.0))

    turn = await voice_turn(session, timeout=60)

    assert turn.end.data.get("status") == "completed", turn.end.data
    t_more_text = time_text_passes(turn.events, len(first_clause))
    started = of(turn.events, AUDIO_STARTED)[0]
    assert started.t < t_more_text, "audio waited for the rest of the reply"
    early = [e for e in of(turn.events, AUDIO_DELTA) if e.t < t_more_text]
    assert len(early) >= 25, len(early)
    assert_speech_like(pcm_of(turn.events), first_clause + second)
    await check_protocol(session)


@pytest.mark.slow
async def test_long_unpunctuated_text_is_not_held_until_the_reply_finishes(session, fake_llm):
    """tts-chunking-first: a long run without punctuation (84 characters, some
    15 s of speech) is spoken while the stream is still open, whatever the
    engine's cut length for unpunctuated text."""
    run_on = (
        "我们今天一起去公园散步然后再去图书馆看看有没有什么新书可以借回来慢慢地读一读"
        "等到下午天气凉快一点的时候再去河边走一走看看夕阳顺便买点新鲜的水果回家晚上再做一顿好吃的饭菜"
    )
    assert len(run_on) >= 80
    fake_llm.reset(Reply(chunks=[run_on, "。"], chunk_delay_s=4.0))

    turn = await voice_turn(session, timeout=90)

    assert turn.end.data.get("status") == "completed", turn.end.data
    t_end_text = time_text_passes(turn.events, len(run_on))
    started = of(turn.events, AUDIO_STARTED)[0]
    assert started.t < t_end_text, "unpunctuated text was held until the stream ended"
    early = [e for e in of(turn.events, AUDIO_DELTA) if e.t < t_end_text]
    assert len(early) >= 25, len(early)
    assert_speech_like(pcm_of(turn.events), run_on + "。")
    await check_protocol(session)


@pytest.mark.slow
async def test_each_sentence_is_spoken_while_the_reply_is_still_streaming(session, fake_llm):
    """tts-chunking-subsequent: a later sentence is spoken as soon as it is
    complete, not at the end of the stream."""
    parts = ["你好呀朋友，", "今天的天气非常不错，我们一起去公园散步吧。", "好吗？"]
    fake_llm.reset(Reply(chunks=parts, chunk_delay_s=5.0))

    turn = await voice_turn(session, timeout=90)

    assert turn.end.data.get("status") == "completed", turn.end.data
    assert text_of(turn.events) == "".join(parts)
    t_second = time_text_passes(turn.events, len(parts[0]))
    t_third = time_text_passes(turn.events, len(parts[0]) + len(parts[1]))
    # The first clause (~1.5 s of audio) is long over when the second sentence
    # arrives 5 s later; audio in between belongs to the second sentence.
    between = [e for e in of(turn.events, AUDIO_DELTA) if t_second < e.t < t_third]
    assert len(between) >= 50, f"only {len(between)} frames while waiting for the third part"
    assert_speech_like(pcm_of(turn.events), "".join(parts))
    await check_protocol(session)


async def test_short_unpunctuated_reply_is_spoken(session, fake_llm):
    """tts-chunking-subsequent: the tail without punctuation is flushed at the end."""
    fake_llm.reset(Reply(text="好的"))

    turn = await voice_turn(session)

    assert turn.end.data.get("status") == "completed", turn.end.data
    assert [e.data.get("text") for e in of(turn.events, TEXT_DONE)] == ["好的"]
    assert len(of(turn.events, AUDIO_DELTA)) >= 10
    assert_speech_like(pcm_of(turn.events), "好的")
    await check_protocol(session)


async def test_reply_without_speakable_text_has_text_but_no_audio(session, fake_llm):
    """tts-clean, response-audio-absent, response-empty-status: emoji and markdown
    are not spoken; a symbol-only reply is still a completed text reply."""
    reply = "**😀👍**"
    fake_llm.reset(Reply(text=reply))

    turn = await voice_turn(session)

    assert turn.end.type == RESPONSE_DONE and turn.end.data.get("status") == "completed", turn.end.data
    assert text_of(turn.events) == reply
    assert [e.data.get("text") for e in of(turn.events, TEXT_DONE)] == [reply]
    kinds = {e.type for e in turn.events}
    assert not kinds & {AUDIO_STARTED, AUDIO_DELTA, AUDIO_DONE}, kinds
    await check_protocol(session)


# ---------------------------------------------------------------------------
# Empty / failed / slow LLM
# ---------------------------------------------------------------------------


async def test_empty_llm_reply_ends_with_status_empty(session, fake_llm):
    """response-empty-status, response-audio-absent"""
    fake_llm.reset(Reply(text=""))

    turn = await voice_turn(session)

    assert turn.end.type == RESPONSE_DONE, turn.end.data
    assert turn.end.data.get("status") == "empty", turn.end.data
    assert [e.type for e in turn.events] == [RESPONSE_DONE]
    await check_protocol(session)


async def test_llm_failure_ends_with_failed_llm_error_and_the_session_survives(session, fake_llm):
    """response-llm-failure, android-error-is-fatal: HTTP 500 on every attempt."""
    fake_llm.reset(Reply(status=500))

    failed = await voice_turn(session, timeout=60)

    assert failed.end.type == RESPONSE_DONE, failed.end.data
    assert failed.end.data.get("status") == "failed", failed.end.data
    assert failed.end.data.get("reason") == "llm_error", failed.end.data
    # Nothing is committed as a finished reply.  (Not frozen: whether a short
    # spoken fallback is played -- PLAN 4.6 allows one.)
    assert not of(failed.events, TEXT_DONE)
    assert "error" not in session.types() and not session.closed.is_set()

    # The session keeps working, and the failed turn's user message is kept.
    fake_llm.reset(Reply(text="我在呢。"))
    ok = await voice_turn(session, WEATHER)

    assert ok.end.data.get("status") == "completed", ok.end.data
    assert ok.rid != failed.rid
    assert_speech_like(pcm_of(ok.events), "我在呢。")
    reqs = [r for r in fake_llm.chat_requests() if ok.transcript and ok.transcript in r.last_user_text()]
    assert reqs, [r.last_user_text() for r in fake_llm.chat_requests()]
    users = [message_text(m.get("content")) for m in reqs[-1].messages if m.get("role") == "user"]
    assert any(failed.transcript in u for u in users[:-1]), users
    await check_protocol(session)


async def test_slow_llm_gets_no_backchannel(session, fake_llm):
    """backchannel-absent-in-rewrite: a slow turn just waits for the real answer."""
    reply = "我想好了，我们去公园吧。"
    fake_llm.reset(Reply(text=reply, first_delay_s=3.0))

    turn = await voice_turn(session, timeout=60)

    assert turn.end.data.get("status") == "completed", turn.end.data
    assert text_of(turn.events) == reply
    assert_speech_like(pcm_of(turn.events), reply)
    assert BACKCHANNEL not in session.types()
    await check_protocol(session)


# -- Need a non-default gateway: kept last, grouped by settings, so that the
# -- pool restarts the gateway once per group.

# Speculative LLM requests are an optimisation the client cannot see; turning
# them off pins the plain request path.  (The Python gateway's speculative path
# turns a mid-stream drop into a "completed" truncated reply -- a known bug that
# this suite does not freeze.)
@pytest.mark.xdist_group("mixed")
async def test_llm_stream_dropped_mid_reply_fails_without_text_done(start_gateway, fake_llm):
    """response-llm-failure: the upstream connection drops after two deltas."""
    gw = start_gateway(MIXED_SETTINGS)
    ws = await Ws.connect(gw)
    try:
        await ws.session_create()
        reply = "你好呀朋友，今天天气真不错。"
        fake_llm.reset(Reply(text=reply, close_mid_stream=True))

        turn = await voice_turn(ws, timeout=60)

        assert turn.end.type == RESPONSE_DONE, turn.end.data
        assert turn.end.data.get("status") == "failed", turn.end.data
        assert turn.end.data.get("reason") == "llm_error", turn.end.data
        assert reply.startswith(text_of(turn.events))
        assert not of(turn.events, TEXT_DONE)
        await check_protocol(ws)
    finally:
        await ws.close()


# TTS failure: the TTS worker is conftest's ``failing_tts`` stub (healthy,
# every synthesis HTTP 500), injected through ECHOBRIDGE_TTS_URL, or the C++
# server's test-only ECHOBRIDGE_FAULT_INJECT=tts_fail (each target ignores the
# other key).  A target that does neither cannot be faulted; the tests then
# skip.


@pytest.fixture
def tts_down_gateway(start_gateway, failing_tts):
    return start_gateway({"ECHOBRIDGE_TTS_URL": failing_tts.url, "ECHOBRIDGE_FAULT_INJECT": "tts_fail"})


def skip_unless_tts_was_asked(gw, failing_tts, before: int) -> None:
    if failing_tts.synth_requests <= before and gw.fault_inject() != "tts_fail":
        pytest.skip("TTS fault could not be injected via ECHOBRIDGE_TTS_URL or ECHOBRIDGE_FAULT_INJECT on this target")


async def test_tts_failure_keeps_the_reply_text_and_ends_failed(tts_down_gateway, failing_tts, fake_llm):
    """response-tts-failure, android-error-is-fatal: TTS fails on the first
    clause.  The client still gets the whole reply (including the part after
    that clause) in output_text.done, no audio at all, then
    response.done{failed, tts_unavailable}; no error, the socket stays open and
    the next utterance gets its own response."""
    reply = "好的，我们明天早上八点出发，记得带上雨伞和水。"
    fake_llm.reset(Reply(text=reply))
    ws = await Ws.connect(tts_down_gateway)
    try:
        await ws.session_create()
        before = failing_tts.synth_requests

        turn = await voice_turn(ws, timeout=60)

        skip_unless_tts_was_asked(tts_down_gateway, failing_tts, before)
        assert turn.end.type == RESPONSE_DONE, turn.end.data
        assert turn.end.data.get("status") == "failed", turn.end.data
        assert turn.end.data.get("reason") == "tts_unavailable", turn.end.data
        # Deltas (if any) are a prefix of the reply; text.done has all of it.
        assert reply.startswith(text_of(turn.events)), text_of(turn.events)
        assert [e.data.get("text") for e in of(turn.events, TEXT_DONE)] == [reply]
        kinds = {e.type for e in turn.events}
        assert not kinds & {AUDIO_STARTED, AUDIO_DELTA, AUDIO_DONE}, kinds
        assert "error" not in ws.types() and not ws.closed.is_set()

        # Not stuck in the failed response: the next utterance is answered.
        second_reply = "明天是晴天。"
        fake_llm.reset(Reply(text=second_reply))
        again = await voice_turn(ws, WEATHER, timeout=60)
        assert again.rid != turn.rid
        assert again.end.type == RESPONSE_DONE and again.end.data.get("status") == "failed", again.end.data
        assert [e.data.get("text") for e in of(again.events, TEXT_DONE)] == [second_reply]
        await check_protocol(ws)
    finally:
        await ws.close()


async def test_greeting_tts_failure_ends_failed_without_text(tts_down_gateway, failing_tts, fake_llm):
    """greeting-tts-failure, android-error-is-fatal: a greeting whose TTS fails
    ends with response.done{failed, tts_unavailable} and nothing else -- no
    text, no audio, no error -- so the app does not wait for it; the next
    greeting gets its own response."""
    ws = await Ws.connect(tts_down_gateway)
    try:
        await ws.session_create()
        before = failing_tts.synth_requests

        _, turn = await greeting(ws, "greet", "欢迎回来，今天想聊点什么呢？")

        skip_unless_tts_was_asked(tts_down_gateway, failing_tts, before)
        assert turn.end.type == RESPONSE_DONE, turn.end.data
        assert turn.end.data.get("status") == "failed", turn.end.data
        assert turn.end.data.get("reason") == "tts_unavailable", turn.end.data
        assert [e.type for e in turn.events] == [RESPONSE_DONE]

        _, again = await greeting(ws, "greet2", "我们接着聊吧。")
        assert again.rid != turn.rid
        assert again.end.type == RESPONSE_DONE and again.end.data.get("status") == "failed", again.end.data
        assert [e.type for e in again.events] == [RESPONSE_DONE]

        await check_protocol(ws)
        assert not of(ws.events, TEXT_DELTA) and not of(ws.events, TEXT_DONE)
        assert fake_llm.chat_requests() == []
    finally:
        await ws.close()
