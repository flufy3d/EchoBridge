"""Black-box contract: response.cancel, half/full duplex input and stop phrases.

Catalogue ids covered here: ``cancel-*``, ``duplex-*``, ``stop-*`` and
``ext-full-duplex-negotiation`` (``var/blackbox/catalogue_merged.json``).
Everything goes over the WebSocket and the fake LLM; the real Silero VAD, ASR
and TTS of the deployment config are in the loop, so speech comes from the
recorded fixtures and every wait on ASR/TTS output is generous.

Frozen on purpose:

* ``response.cancel`` during a response -> exactly one ``response.canceled``
  for it within 300 ms, then nothing more for that ``response_id``; no
  ``output_text.done`` / ``output_audio.done`` / ``response.done`` for it.
  The old audio is really gone (PLAN §4.6 #5): every ``output_audio.delta``
  after ``response.canceled`` belongs to a newer response and follows that
  response's own ``output_audio.started``.
* A cancel naming another response is ignored; with nothing active a cancel is
  silent.
* Half duplex ignores microphone audio while a response is active, and the
  dropped audio never surfaces later (next transcript, LLM request).  Full
  duplex (a truthy ``full_duplex`` in ``extension.audio.input``,
  ``session.audio.input`` or ``session.extension.audio.input``, or
  ``ECHOBRIDGE_FULL_DUPLEX=1``) lets the user barge in by voice: the old
  answer is canceled within 1.5 s of the end of the speech and
  ``transcription.started`` is withheld while the answer plays.
* A cancel that drops an open segment (``tap``, ``client``) leaves a VAD that
  turns the next utterance into a clean turn of its own.
* Stop phrases end the turn without an LLM answer.
* Answers that play to the end carry speech-like audio of a plausible length
  for their text (``harness.assert_speech_like``).

Deliberately not frozen (see the catalogue's ``suspected_bugs``): orphaned
``transcription.started`` items without a terminal event, a ``failed`` event
for short noise during playback, whether a spoken stop over the answer also
gets ``response.done{stopped}``, the history after a cancel during a tool wait,
whether a full-duplex segment whose ASR is rejected kills the answer
(``duplex-rejected-asr-loses-response``: the C++ gateway keeps it), the numbering scheme of
response/item ids, when exactly a full-duplex gateway barges in (at the end
of the segment, or as soon as speech is confirmed: the app's own cancel then
finds nothing active and is silent), what becomes of a half-duplex segment
that is open when a response begins (dropped, ``failed``, or transcribed into
a turn after the response), and speculative LLM requests for a stop phrase
that the gateway aborts before their end.
"""

from __future__ import annotations

import asyncio
import base64
import difflib
import re
import threading
import time
from typing import Any, Callable

import pytest

from .harness import (
    MIXED_SETTINGS_2,
    Event,
    Reply,
    ToolCallSpec,
    Ws,
    assert_speech_like,
    default_extension,
    default_session,
    load_pcm16k,
    response_events,
    route_replies,
    silence,
)

STARTED = "conversation.item.input_audio_transcription.started"
DELTA = "conversation.item.input_audio_transcription.delta"
COMPLETED = "conversation.item.input_audio_transcription.completed"
FAILED = "conversation.item.input_audio_transcription.failed"
TRANSCRIPTION = (STARTED, DELTA, COMPLETED, FAILED)

TEXT_DELTA = "response.output_text.delta"
TEXT_DONE = "response.output_text.done"
AUDIO_STARTED = "response.output_audio.started"
AUDIO_DELTA = "response.output_audio.delta"
AUDIO_DONE = "response.output_audio.done"
TOOL_CALLS = "response.function_call_arguments.done"
OUTPUT = (TEXT_DELTA, AUDIO_STARTED, AUDIO_DELTA)
TERMINAL = (TEXT_DONE, AUDIO_DONE, "response.done")

# Session-wide invariants (the same rules as test_response.check_protocol,
# kept local so this file does not depend on another test module).
VOCABULARY = {
    "session.created",
    "session.updated",
    "session.closed",
    *TRANSCRIPTION,
    TEXT_DELTA,
    TEXT_DONE,
    AUDIO_STARTED,
    AUDIO_DELTA,
    AUDIO_DONE,
    TOOL_CALLS,
    "response.done",
    "response.canceled",
    "error",
}
RESPONSE_SCOPED = {
    TEXT_DELTA, TEXT_DONE, AUDIO_STARTED, AUDIO_DELTA, AUDIO_DONE, TOOL_CALLS, "response.done", "response.canceled",
}
RESPONSE_END = ("response.done", "response.canceled")
DONE_STATUSES = {"completed", "empty", "failed", "tool_calls", "stopped"}
FRAME_BYTES = 960  # 20 ms @ 24 kHz mono PCM16
FRAME_S = 0.020
# Paced audio may run one frame ahead of real time, plus a stall of the
# receiving test process (other suites share the machine).
PACING_SLACK_S = FRAME_S + 0.230

# Contract: response.canceled arrives within 300 ms of response.cancel.
CANCEL_BOUND_S = 0.3
# Full-duplex voice barge-in: the old answer is canceled within this long
# after the last speech frame was sent (500 ms endpoint plus slack; the
# Python gateway, which cancels at the endpoint, measured 0.54-0.55 s).
BARGE_IN_CANCEL_BOUND_S = 1.5

# The follow-up utterance after dropped audio.  Not thanks.wav: that one
# sits near the Silero threshold and flips to "empty speech" with the frame
# alignment (see test_context.py).
QUESTION_WAV = "question"
QUESTION_TEXT = "你好呀，今天过得怎么样？"
# Words of weather.wav ("明天北京的天气怎么样？") that must not leak into a
# later item or LLM request after that speech was dropped.
WEATHER_WORDS = ("天气", "北京")
MIN_SIMILARITY = 0.7

# ~13 s of speech: stays active through any barge-in scenario below.
LONG_GREETING = (
    "从前有一座山，山上有一座庙，庙里住着一个老和尚和一个小和尚。"
    "每天傍晚，老和尚都会坐在门口，给小和尚讲一个很长很长的故事。"
)
# ~7 s: long enough to talk over, short enough to wait for.
MEDIUM_GREETING = "今天天气真不错，我们一起去公园散散步吧，顺便看看湖边的花开了没有。"
# ~2 s.
SHORT_GREETING = "好的，我知道了，你说吧。"

LONG_ANSWER = "这是一段很长的回答，用来保证取消的时候回复还在进行当中。" * 4
MEDIUM_ANSWER = "明天北京晴，最高二十五度，很适合出门散步。"

WEATHER_TOOL = {
    "type": "function",
    "name": "get_weather",
    "description": "查询城市天气",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}


# ---------------------------------------------------------------------------
# Helpers (kept local: harness.py is shared)
# ---------------------------------------------------------------------------


class TrackedReply(Reply):
    """A scripted streaming reply that records how far the fake LLM got.

    The fake LLM pulls one chunk at a time and stops when its write to the
    gateway's connection fails, so ``ended`` set with ``completed`` False means
    the gateway closed the stream before the end.
    """

    def __init__(self, text: str, chunk_delay_s: float) -> None:
        super().__init__(text=text, chunk_delay_s=chunk_delay_s)
        self.total = len(Reply.text_chunks(self))
        self.sent = 0
        self.completed = False
        self.ended = threading.Event()

    def text_chunks(self):  # type: ignore[override]
        return self._stream()

    def _stream(self):
        try:
            for piece in Reply.text_chunks(self):
                self.sent += 1
                yield piece
            self.completed = True
        finally:
            self.ended.set()


def audio(name: str) -> bytes:
    return load_pcm16k(f"blackbox-audio/{name}.wav")


def clip(name: str, start_ms: int, end_ms: int) -> bytes:
    return audio(name)[start_ms * 32 : end_ms * 32]


def pos(ws: Ws, event: Event) -> int:
    for i, e in enumerate(ws.events):
        if e is event:
            return i
    raise ValueError("event not recorded")


def rid_is(response_id: str) -> Callable[[dict[str, Any]], bool]:
    return lambda d: d.get("response_id") == response_id


def rid_not_in(*response_ids: str) -> Callable[[dict[str, Any]], bool]:
    return lambda d: bool(d.get("response_id")) and d.get("response_id") not in response_ids


async def open_session(ws: Ws, *, full_duplex: bool = False, tools: list | None = None) -> None:
    """session.create like the app sends it, optionally advertising full duplex."""
    body = default_session()
    if tools is not None:
        body["tools"] = tools
    extension: dict[str, Any] = {
        "asr": {"extra": {}},
        "tts": {"extra": {}},
        "dialog": {"extra": {"enable_loudness_norm": True}},
    }
    if full_duplex:
        extension["audio"] = {"input": {"full_duplex": True}}
    await ws.send({"type": "session.create", "event_id": "bb_create", "session": body, "extension": extension})
    await ws.wait_for("session.created", timeout=20)


async def start_greeting(ws: Ws, text: str) -> str:
    """Commit a greeting and return its response_id once its audio starts."""
    n = ws.index()
    await ws.send({"type": "speech_text_buffer.commit", "text": text})
    started = await ws.wait_for(AUDIO_STARTED, after=n, timeout=45)
    rid = started.data.get("response_id")
    assert isinstance(rid, str) and rid
    return rid


async def cancel(ws: Ws, **fields: Any) -> float:
    return await ws.send({"type": "response.cancel", **fields})


async def wait_count(
    ws: Ws,
    type_: str,
    n: int,
    *,
    where: Callable[[dict[str, Any]], bool] | None = None,
    after: int = 0,
    timeout: float = 30.0,
) -> list[Event]:
    deadline = time.monotonic() + timeout
    while True:
        hits = [e for e in ws.events[after:] if e.type == type_ and (where is None or where(e.data))]
        if len(hits) >= n:
            return hits
        if time.monotonic() > deadline:
            raise TimeoutError(f"only {len(hits)}/{n} {type_} in {timeout}s; saw {ws.types()[-30:]}")
        await asyncio.sleep(0.02)


async def wait_ended(reply: TrackedReply, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while not reply.ended.is_set() and time.monotonic() < deadline:
        await asyncio.sleep(0.05)


async def start_slow_turn(ws: Ws, fake_llm, reply: Reply, wav: str = "thanks") -> tuple[str, int]:
    """Speak ``wav``; return (response_id, index) once two text deltas arrived."""
    fake_llm.script(reply)
    n = ws.index()
    await ws.say(audio(wav))
    await ws.wait_for(COMPLETED, after=n, timeout=30)
    first = await ws.wait_for(TEXT_DELTA, after=n, timeout=30)
    rid = first.data.get("response_id")
    assert isinstance(rid, str) and rid
    await wait_count(ws, TEXT_DELTA, 2, where=rid_is(rid), after=n, timeout=20)
    return rid, n


def assert_cleanly_canceled(ws: Ws, rid: str, canceled: Event) -> None:
    """One canceled for ``rid``, nothing for ``rid`` after it, no terminal events."""
    assert canceled.data.get("response_id") == rid
    assert [e.data.get("response_id") for e in ws.of_type("response.canceled")].count(rid) == 1
    later = [e.type for e in ws.events[pos(ws, canceled) + 1 :] if e.data.get("response_id") == rid]
    assert later == [], f"events for canceled {rid} after response.canceled: {later}"
    terminal = [e.type for e in response_events(ws, rid) if e.type in TERMINAL]
    assert terminal == [], f"canceled {rid} got terminal events {terminal}"


def tool_result(call_id: str, text: str) -> dict[str, Any]:
    return {
        "type": "conversation.item.create",
        "items": [
            {
                "type": "message",
                "role": "tool",
                "call_id": call_id,
                "content": [{"type": "input_text", "text": text}],
            }
        ],
    }


def requests_with_user_text(fake_llm, text: str) -> list:
    needle = text.strip()
    return [r for r in fake_llm.chat_requests() if needle and needle in r.last_user_text()]


async def assert_never_answered(fake_llm, marker: str, timeout: float = 15.0) -> None:
    """No chat request whose user turn carries ``marker`` (a stop phrase) is
    answered.  A speculative request the gateway aborted before the end of
    its stream is fine: it never reaches the client.  Waits for such requests
    to end first; use a slow reply so an aborting gateway has time to abort."""
    reqs = [r for r in fake_llm.chat_requests() if marker in r.last_user_text()]
    deadline = time.monotonic() + timeout
    while any(r.ended_at is None for r in reqs) and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    answered = [(r.last_user_text(), r.completed) for r in reqs if not r.aborted]
    assert answered == [], f"a stop phrase was sent to the LLM and not aborted: {answered}"


def user_texts(req) -> list[str]:
    out = []
    for m in req.messages:
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        out.append(str(content or ""))
    return out


def norm(text: str) -> str:
    """Drop whitespace and punctuation (ASCII and CJK) for transcript compares."""
    return re.sub(r"[\s\W_]+", "", text or "")


def similar(transcript: str, expected: str) -> float:
    return difflib.SequenceMatcher(None, norm(transcript), norm(expected)).ratio()


def pcm_of(ws: Ws, response_id: str) -> bytes:
    return b"".join(
        base64.b64decode(e.data.get("delta", ""))
        for e in ws.events
        if e.type == AUDIO_DELTA and e.data.get("response_id") == response_id
    )


def assert_old_audio_gone(ws: Ws, canceled: Event, *, new_response: bool) -> None:
    """PLAN §4.6 #5: after ``response.canceled`` no audio of the old response
    reaches the client, tagged with its id, with no id or with another one.

    ``new_response=False`` (a quiet window): no ``output_audio.delta`` at all
    after the cancel.  ``new_response=True``: every later delta belongs to a
    response other than the canceled one whose ``output_audio.started`` came
    after the cancel and before the delta."""
    old = canceled.data.get("response_id")
    k = pos(ws, canceled)
    later = [(i, e) for i, e in enumerate(ws.events) if i > k and e.type == AUDIO_DELTA]
    if not new_response:
        assert later == [], (
            f"{len(later)} output_audio.delta after response.canceled{{{old}}}, "
            f"ids {sorted({str(e.data.get('response_id')) for _, e in later})}"
        )
        return
    first_started: dict[Any, int] = {}
    for i, e in enumerate(ws.events):
        if e.type == AUDIO_STARTED:
            first_started.setdefault(e.data.get("response_id"), i)
    for i, e in later:
        rid = e.data.get("response_id")
        assert isinstance(rid, str) and rid and rid != old, f"audio delta {i} after the cancel has id {rid!r}"
        s = first_started.get(rid)
        assert s is not None and k < s < i, (
            f"audio delta {i} of {rid} does not follow its own output_audio.started "
            f"(at {s}) after response.canceled (at {k})"
        )


def assert_real_time(deltas: list[Event]) -> None:
    """Frames i..j-1 never arrive faster than real time, give or take one
    frame plus receive jitter."""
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
    terminals = [i for i, k in enumerate(kinds) if k in RESPONSE_END]
    assert len(terminals) <= 1, f"{where}: {len(terminals)} terminal events"
    if terminals:
        assert terminals[0] == len(kinds) - 1, f"{where}: events after the terminal event"
        end = evs[terminals[0]]
        if end.type == "response.done":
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
    elif terminals and evs[terminals[0]].type == "response.done":
        assert not started and not audio_done, f"{where}: audio events without audio"
    text_deltas = [i for i, k in enumerate(kinds) if k == TEXT_DELTA]
    text_done = [i for i, k in enumerate(kinds) if k == TEXT_DONE]
    assert len(text_done) <= 1, where
    if text_done:
        assert all(i < text_done[0] for i in text_deltas), f"{where}: text delta after output_text.done"
        if audio_done:
            assert audio_done[0] < text_done[0], f"{where}: output_text.done before output_audio.done"


async def check_invariants(ws: Ws, settle_s: float = 0.3) -> None:
    """Session-wide invariants (test_response.check_protocol): known event
    types only, no ``error``, no backchannel, socket open, and per response
    one terminal event at most (the last), audio framing and pacing."""
    await ws.quiet(settle_s)
    types = ws.types()
    unknown = sorted(set(types) - VOCABULARY)
    assert not unknown, f"unexpected downstream event types {unknown}"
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


def app_cancel_preempted(ws: Ws, n: int) -> Event | None:
    """The gateway's own ``response.canceled`` after index ``n``, if a
    full-duplex gateway already barged in on the speech before the app's
    cancel (allowed: the app's cancel then finds nothing active)."""
    early = [e for e in ws.events[n:] if e.type == "response.canceled"]
    return early[0] if early else None


async def assert_clean_follow_up_turn(ws: Ws, fake_llm, *, dropped_item: str | None = None) -> str:
    """Speak question.wav after speech that was dropped (weather.wav) and
    require a clean turn: exactly one ``started`` and one ``completed``, for
    one new item, whose transcript is that question with nothing of the
    dropped speech in it, then a completed answer whose LLM request ends with
    exactly that transcript and no user message with the dropped words.
    (Speculative requests the gateway discarded are not looked at.)  Catches
    a VAD left stuck open (no endpoint) and dropped audio leaking into the
    next item or the conversation.  Returns the transcript."""
    m = ws.index()
    await ws.say(audio(QUESTION_WAV))
    completed = await ws.wait_for(COMPLETED, after=m, timeout=30)
    done = await ws.wait_for("response.done", after=pos(ws, completed), timeout=60)
    assert done.data.get("status") == "completed", done.data
    await ws.quiet(0.3)
    asr = [(e.type, e.data.get("item_id")) for e in ws.events[m:] if e.type in TRANSCRIPTION]
    started = [e for e in ws.events[m:] if e.type == STARTED]
    completes = [e for e in ws.events[m:] if e.type == COMPLETED]
    assert len(started) == 1 and len(completes) == 1, asr
    item = completed.data.get("item_id")
    assert isinstance(item, str) and item and started[0].data.get("item_id") == item, asr
    assert pos(ws, started[0]) < pos(ws, completed)
    if dropped_item is not None:
        assert item != dropped_item, "the dropped item was continued"
    transcript = str(completed.data.get("transcript", ""))
    assert not [w for w in WEATHER_WORDS if w in transcript], f"dropped speech leaked: {transcript!r}"
    assert similar(transcript, QUESTION_TEXT) >= MIN_SIMILARITY, transcript
    answered = [r for r in fake_llm.chat_requests() if not r.aborted]
    assert answered, "no LLM request for the follow-up turn"
    req = answered[-1]
    assert req.last_user_text().strip() == transcript.strip(), req.last_user_text()
    leaked = [t for t in user_texts(req) if any(w in t for w in WEATHER_WORDS)]
    assert leaked == [], f"dropped speech reached the conversation: {leaked}"
    return transcript


# ---------------------------------------------------------------------------
# response.cancel
# ---------------------------------------------------------------------------


async def test_cancel_active_greeting_emits_one_prompt_canceled(session):
    """cancel-active-emits-canceled, cancel-during-greeting, cancel-latency,
    cancel-no-events-after"""
    rid = await start_greeting(session, LONG_GREETING)
    await wait_count(session, AUDIO_DELTA, 5, where=rid_is(rid), timeout=20)

    t_sent = await cancel(session)
    canceled = await session.wait_for("response.canceled", timeout=5)
    assert canceled.t - t_sent < CANCEL_BOUND_S, f"cancel took {canceled.t - t_sent:.3f}s"

    await session.quiet(1.5)
    assert len(session.of_type("response.canceled")) == 1
    assert_cleanly_canceled(session, rid, canceled)
    assert_old_audio_gone(session, canceled, new_response=False)
    await check_invariants(session)


async def test_cancel_mid_turn_stops_output_and_aborts_llm_stream(session, fake_llm):
    """cancel-partial-shape, cancel-no-events-after, cancel-aborts-upstream-llm,
    cancel-latency, cancel-active-emits-canceled"""
    reply = TrackedReply(LONG_ANSWER, chunk_delay_s=0.15)
    rid, n = await start_slow_turn(session, fake_llm, reply)
    requests_before = len(fake_llm.chat_requests())
    assert not reply.ended.is_set(), "precondition: the LLM stream is still running"

    t_sent = await cancel(session, response_id=rid)
    canceled = await session.wait_for("response.canceled", after=n, timeout=5)
    assert canceled.t - t_sent < CANCEL_BOUND_S, f"cancel took {canceled.t - t_sent:.3f}s"

    # The upstream SSE stream is closed by the gateway, long before its end.
    await wait_ended(reply, timeout=3.0)
    assert reply.ended.is_set() and not reply.completed, (
        f"LLM stream not aborted: sent {reply.sent}/{reply.total} chunks"
    )
    await session.quiet(1.5)
    assert len(fake_llm.chat_requests()) == requests_before, "no retry or new request after cancel"
    assert not [r for r in fake_llm.chat_requests() if r.t > canceled.t]

    # Text already streamed stays streamed; the response just ends with canceled.
    deltas_before = [e for e in session.events[n : pos(session, canceled)] if e.type == TEXT_DELTA]
    assert len(deltas_before) >= 2
    assert_cleanly_canceled(session, rid, canceled)
    assert_old_audio_gone(session, canceled, new_response=False)
    await check_invariants(session)


async def test_duplicate_cancel_emits_single_canceled(session):
    """cancel-idempotent"""
    rid = await start_greeting(session, LONG_GREETING)
    await cancel(session)
    await cancel(session)
    await cancel(session, response_id=rid)
    await session.quiet(1.5)
    assert [e.data.get("response_id") for e in session.of_type("response.canceled")] == [rid]
    canceled = session.of_type("response.canceled")[0]
    assert_cleanly_canceled(session, rid, canceled)
    assert_old_audio_gone(session, canceled, new_response=False)
    await check_invariants(session)


async def test_cancel_while_idle_is_silent(session):
    """cancel-idle-noop"""
    await asyncio.sleep(0.5)  # let any session.create follow-ups arrive
    n = session.index()
    await cancel(session)
    await cancel(session, reason="client")
    await cancel(session, reason="barge_in")
    await cancel(session, response_id="resp_not_active", reason="tap")
    later = await session.quiet(1.0)
    noisy = [e.type for e in later if e.type.startswith("response.") or e.type == "error" or e.type in TRANSCRIPTION]
    assert noisy == []
    assert not session.closed.is_set()

    # The session is unaffected: the next response plays to the end.
    rid = await start_greeting(session, SHORT_GREETING)
    done = await session.wait_for("response.done", after=n, where=rid_is(rid), timeout=60)
    assert done.data.get("status") == "completed"
    assert_speech_like(pcm_of(session, rid), SHORT_GREETING)
    await check_invariants(session)


async def test_cancel_naming_another_response_is_ignored(session):
    """cancel-stale-response-id, cancel-response-id-numbering (ids unique and stable)"""
    first = await start_greeting(session, LONG_GREETING)
    await cancel(session, response_id=first)
    canceled = await session.wait_for("response.canceled", where=rid_is(first), timeout=5)

    n = session.index()
    second = await start_greeting(session, SHORT_GREETING)
    assert second != first
    await cancel(session, response_id=first)  # late cancel for the old response
    await cancel(session, response_id="resp_does_not_exist")
    done = await session.wait_for("response.done", after=n, where=rid_is(second), timeout=60)
    assert done.data.get("status") == "completed"
    assert [e.data.get("response_id") for e in session.of_type("response.canceled")] == [first]
    # Every response-scoped event of the second response carries its id.
    ids = {e.data.get("response_id") for e in session.events[n:] if e.type.startswith("response.")}
    assert ids == {second}
    assert_old_audio_gone(session, canceled, new_response=True)
    assert_speech_like(pcm_of(session, second), SHORT_GREETING)
    await check_invariants(session)


async def test_cancel_with_empty_response_id_cancels_active(session):
    """cancel-stale-response-id (an empty response_id is not a stale id)"""
    rid = await start_greeting(session, LONG_GREETING)
    t_sent = await cancel(session, response_id="")
    canceled = await session.wait_for("response.canceled", timeout=5)
    assert canceled.t - t_sent < CANCEL_BOUND_S
    await session.quiet(1.0)
    assert_cleanly_canceled(session, rid, canceled)
    assert_old_audio_gone(session, canceled, new_response=False)
    await check_invariants(session)


async def test_greeting_commit_supersedes_active_greeting(session):
    """cancel-greeting-supersedes, cancel-response-id-numbering (new id)"""
    first = await start_greeting(session, LONG_GREETING)
    n = session.index()
    await session.send({"type": "speech_text_buffer.commit", "text": SHORT_GREETING})
    canceled = await session.wait_for("response.canceled", after=n, timeout=5)
    started = await session.wait_for(AUDIO_STARTED, after=n, where=rid_not_in(first), timeout=45)
    second = started.data["response_id"]
    assert pos(session, canceled) < pos(session, started)
    done = await session.wait_for("response.done", after=n, where=rid_is(second), timeout=60)
    assert done.data.get("status") == "completed"
    assert_cleanly_canceled(session, first, canceled)
    # No old audio after the cancel, under any id; the new greeting's audio is
    # its own text only (old audio glued on in front would be too long).
    assert_old_audio_gone(session, canceled, new_response=True)
    assert_speech_like(pcm_of(session, second), SHORT_GREETING)
    await check_invariants(session)


async def test_greeting_commit_supersedes_active_turn(session, fake_llm):
    """cancel-greeting-supersedes, cancel-aborts-upstream-llm"""
    reply = TrackedReply(LONG_ANSWER, chunk_delay_s=0.15)
    rid, n = await start_slow_turn(session, fake_llm, reply)
    m = session.index()
    await session.send({"type": "speech_text_buffer.commit", "text": SHORT_GREETING})
    canceled = await session.wait_for("response.canceled", after=m, timeout=5)
    started = await session.wait_for(AUDIO_STARTED, after=m, where=rid_not_in(rid), timeout=45)
    greeting = started.data["response_id"]
    assert pos(session, canceled) < pos(session, started)
    done = await session.wait_for("response.done", after=m, where=rid_is(greeting), timeout=60)
    assert done.data.get("status") == "completed"
    assert not [e for e in response_events(session, greeting) if e.type.startswith("response.output_text")]
    assert_cleanly_canceled(session, rid, canceled)
    assert_old_audio_gone(session, canceled, new_response=True)
    assert_speech_like(pcm_of(session, greeting), SHORT_GREETING)
    await wait_ended(reply, timeout=3.0)
    assert reply.ended.is_set() and not reply.completed
    await check_invariants(session)


async def test_cancel_during_llm_retry_backoff_prevents_retry(session, fake_llm):
    """cancel-suppresses-llm-retry"""
    fake_llm.script(Reply(status=503), Reply(text="这句话不应该被请求到。"))
    n = session.index()
    await session.say(audio("thanks"), tail_silence_ms=700)
    await session.wait_for(COMPLETED, after=n, timeout=30)
    await asyncio.to_thread(fake_llm.wait_chat, 1, 10)

    t_sent = await cancel(session)
    canceled = await session.wait_for("response.canceled", after=n, timeout=5)
    assert canceled.t - t_sent < CANCEL_BOUND_S
    rid = canceled.data.get("response_id")
    assert isinstance(rid, str) and rid
    await session.quiet(2.5)
    late = [r for r in fake_llm.chat_requests() if r.t > canceled.t]
    assert late == [], "the failed request must not be retried after a cancel"
    assert_cleanly_canceled(session, rid, canceled)
    assert_old_audio_gone(session, canceled, new_response=False)
    await check_invariants(session)


async def test_cancel_naming_pre_tool_hop_response_is_ignored(ws, fake_llm):
    """cancel-tool-hop-fencing"""
    await open_session(ws, tools=[WEATHER_TOOL])
    # Routed by (user turn, tool hop): a speculative request the gateway drops
    # gets the same answer as the one that is served.
    fake_llm.respond(route_replies({
        (1, 0): Reply(text="", tool_calls=[ToolCallSpec("get_weather", {"city": "北京"}, call_id="call_bb_w")]),
        (1, 1): Reply(text=MEDIUM_ANSWER, chunk_delay_s=0.05),
    }))
    n = ws.index()
    await ws.say(audio("weather"))
    call = await ws.wait_for("response.function_call_arguments.done", after=n, timeout=40)
    hop1 = call.data["response_id"]
    call_id = call.data["items"][0]["call_id"]
    await ws.send(tool_result(call_id, "晴，二十五度。"))
    done1 = await ws.wait_for("response.done", after=n, where=rid_is(hop1), timeout=20)
    assert done1.data.get("status") == "tool_calls"
    first2 = await ws.wait_for((TEXT_DELTA, AUDIO_STARTED), after=pos(ws, done1), where=rid_not_in(hop1), timeout=30)
    hop2 = first2.data["response_id"]
    assert hop2 != hop1
    assert not [e for e in response_events(ws, hop2) if e.type == "response.done"], "precondition: hop 2 active"

    await cancel(ws, response_id=hop1)
    done2 = await ws.wait_for("response.done", after=n, where=rid_is(hop2), timeout=60)
    assert done2.data.get("status") == "completed"
    assert ws.of_type("response.canceled") == []
    assert_speech_like(pcm_of(ws, hop2), MEDIUM_ANSWER)
    await check_invariants(ws)


async def test_cancel_during_tool_wait(ws, fake_llm):
    """cancel-during-tool-wait, cancel-tool-hop-fencing (cancel naming the
    current hop works)"""
    await open_session(ws, tools=[WEATHER_TOOL])
    fake_llm.script(Reply(text="", tool_calls=[ToolCallSpec("get_weather", {"city": "北京"}, call_id="call_bb_w")]))
    n = ws.index()
    await ws.say(audio("weather"))
    call = await ws.wait_for("response.function_call_arguments.done", after=n, timeout=40)
    rid = call.data["response_id"]
    call_id = call.data["items"][0]["call_id"]
    requests_before = len(fake_llm.chat_requests())

    t_sent = await cancel(ws, response_id=rid)
    canceled = await ws.wait_for("response.canceled", after=n, timeout=5)
    assert canceled.t - t_sent < CANCEL_BOUND_S

    # A result that arrives after the cancel does not resume the turn.
    await ws.send(tool_result(call_id, "晴，二十五度。"))
    later = await ws.quiet(2.0)
    assert [e.type for e in later if e.type.startswith("response.")] == []
    assert len(fake_llm.chat_requests()) == requests_before
    assert_cleanly_canceled(ws, rid, canceled)
    assert_old_audio_gone(ws, canceled, new_response=False)

    # The session carries on with a normal turn.
    fake_llm.script(Reply(text="好的，不客气。"))
    k = ws.index()
    await ws.say(audio("thanks"))
    done = await ws.wait_for("response.done", after=k, timeout=60)
    assert done.data.get("status") == "completed"
    await check_invariants(ws)


async def test_session_close_mid_response_sends_no_canceled(session, fake_llm):
    """cancel-session-close-mid-response"""
    reply = TrackedReply(LONG_ANSWER, chunk_delay_s=0.15)
    rid, _ = await start_slow_turn(session, fake_llm, reply)
    m = session.index()
    await session.send({"type": "session.close"})
    closed = await session.wait_for("session.closed", after=m, timeout=5)
    assert closed.data.get("reason") == "client"
    await asyncio.wait_for(session.closed.wait(), 5)
    assert session.close_code == 1000
    after = [e.type for e in session.events[m:]]
    assert "response.canceled" not in after and "response.done" not in after, after
    await wait_ended(reply, timeout=3.0)
    assert reply.ended.is_set() and not reply.completed, "the LLM stream must be aborted on close"


# ---------------------------------------------------------------------------
# Half duplex (default)
# ---------------------------------------------------------------------------


@pytest.mark.slow
async def test_half_duplex_ignores_speech_during_response(session, fake_llm):
    """duplex-half-drops-audio (the dropped audio stays dropped: it is not
    put in front of the next utterance)"""
    rid = await start_greeting(session, MEDIUM_GREETING)
    n = session.index()
    await session.say(audio("weather"))
    t_sent_all = time.monotonic()
    done = await session.wait_for("response.done", after=n, where=rid_is(rid), timeout=60)
    assert done.data.get("status") == "completed"
    assert done.t > t_sent_all, "precondition: all speech was sent while the answer played"
    seen = [e.type for e in session.events[n:]]
    assert not [t for t in seen if t in TRANSCRIPTION], seen
    assert "response.canceled" not in seen
    assert fake_llm.chat_requests() == []
    assert_speech_like(pcm_of(session, rid), MEDIUM_GREETING)

    await assert_clean_follow_up_turn(session, fake_llm)
    await check_invariants(session)


@pytest.mark.slow
async def test_half_duplex_open_segment_does_not_interrupt_response(session, fake_llm):
    """duplex-boundary-orphans-item (frozen part: a segment that is open when
    a response begins does not interrupt or cancel the response and gets at
    most one terminal event; whether it is dropped, ``failed``, or completed
    and answered after the response is not frozen)"""
    pcm = audio("weather")
    head, rest = pcm[: 1400 * 32], pcm[1400 * 32 :]
    n = session.index()
    await session.append_pcm(head)
    started = await session.wait_for(STARTED, after=n, timeout=5)
    item = started.data.get("item_id")
    assert isinstance(item, str) and item

    m = session.index()
    await session.send({"type": "speech_text_buffer.commit", "text": MEDIUM_GREETING})
    await session.append_pcm(rest + silence(900))
    t_sent_all = time.monotonic()
    audio_started = await session.wait_for(AUDIO_STARTED, after=m, timeout=45)
    rid = audio_started.data["response_id"]
    done = await session.wait_for("response.done", after=m, where=rid_is(rid), timeout=60)
    assert done.data.get("status") == "completed"
    assert done.t > t_sent_all, "precondition: the rest of the speech was sent while the greeting played"
    await session.quiet(0.5)
    # The greeting is neither canceled nor interleaved with another response.
    assert "response.canceled" not in session.types()
    during = {e.data.get("response_id") for e in session.events[m : pos(session, done) + 1] if e.type in RESPONSE_SCOPED}
    assert during == {rid}, during
    assert_speech_like(pcm_of(session, rid), MEDIUM_GREETING)
    # Only that item shows up (the rest of the speech came while the greeting
    # played: half duplex ignores it), with at most one terminal event.
    asr = [(e.type, e.data.get("item_id")) for e in session.events[n:] if e.type in TRANSCRIPTION]
    assert {i for _, i in asr} == {item}, asr
    terminal = [e for e in session.events[n:] if e.type in (COMPLETED, FAILED)]
    assert len(terminal) <= 1, asr
    if terminal and terminal[0].type == COMPLETED:
        # Transcribed: it may become a turn, answered after the greeting.
        transcript = str(terminal[0].data.get("transcript", ""))
        later = await session.wait_for("response.done", after=pos(session, done) + 1, timeout=60)
        assert later.data.get("status") == "completed", later.data
        assert requests_with_user_text(fake_llm, transcript)
    else:
        later_events = [e.type for e in session.events[pos(session, done) + 1 :] if e.type in RESPONSE_SCOPED]
        assert later_events == [], later_events
        assert fake_llm.chat_requests() == []
    await check_invariants(session)


async def test_half_duplex_app_cancel_then_speech_is_normal_turn(session, fake_llm):
    """duplex-half-app-barge-in-flow"""
    gid = await start_greeting(session, LONG_GREETING)
    t_sent = await cancel(session, reason="barge_in", response_id=gid)
    canceled = await session.wait_for("response.canceled", timeout=5)
    assert canceled.t - t_sent < CANCEL_BOUND_S

    # respond(), not script(): every request, speculative or not, gets this
    # answer, so the speech check below holds whichever one is served.
    fake_llm.respond(Reply(text="明天北京晴。"))
    n = session.index()
    await session.say(audio("weather"))
    started = await session.wait_for(STARTED, after=n, timeout=10)
    completed = await session.wait_for(COMPLETED, after=n, timeout=30)
    assert completed.data.get("item_id") == started.data.get("item_id")
    transcript = completed.data["transcript"]
    assert "天气" in transcript
    done = await session.wait_for("response.done", after=n, timeout=60)
    assert done.data.get("status") == "completed"
    assert done.data.get("response_id") != gid
    assert requests_with_user_text(fake_llm, transcript)
    assert_cleanly_canceled(session, gid, canceled)
    assert_old_audio_gone(session, canceled, new_response=True)
    assert_speech_like(pcm_of(session, done.data["response_id"]), "明天北京晴。")
    await check_invariants(session)


@pytest.mark.slow
async def test_tap_cancel_while_idle_abandons_open_utterance(session, fake_llm):
    """cancel-reason-tap (idle: the in-progress utterance never becomes a turn
    and the next one is a clean turn of its own; whether the orphaned item
    gets ``failed`` is not frozen)"""
    n = session.index()
    await session.append_pcm(audio("weather"))
    await session.append_pcm(silence(120))
    started = await session.wait_for(STARTED, after=n, timeout=5)
    assert not session.of_type(COMPLETED), "precondition: the utterance is still open"
    dropped = started.data.get("item_id")
    assert isinstance(dropped, str) and dropped

    await cancel(session, reason="tap")
    await session.append_pcm(silence(1200))
    await session.quiet(1.5)
    assert not [e for e in session.events[n:] if e.type == COMPLETED]
    assert not [e.type for e in session.events[n:] if e.type.startswith("response.")]

    # The VAD is not stuck and the abandoned audio does not leak into the next item.
    await assert_clean_follow_up_turn(session, fake_llm, dropped_item=dropped)
    await check_invariants(session)


# ---------------------------------------------------------------------------
# Full duplex (extension.audio.input.full_duplex = true)
# ---------------------------------------------------------------------------


@pytest.mark.slow
async def test_full_duplex_voice_barge_in_cancels_and_starts_new_turn(ws, fake_llm):
    """duplex-full-gateway-barge-in, duplex-full-no-started,
    cancel-response-id-numbering (new id after a cancel)"""
    await open_session(ws, full_duplex=True)
    # respond(), not script(): every request, speculative or not, gets this
    # answer, so the speech check below holds whichever one is served.
    fake_llm.respond(Reply(text="明天北京晴，二十五度。"))
    gid = await start_greeting(ws, LONG_GREETING)
    n = ws.index()
    t_speech = await ws.say(audio("weather"))

    canceled = await ws.wait_for("response.canceled", after=n, timeout=20)
    # The old answer stops at the latest by the endpoint (plus slack), not
    # only after ASR and the LLM while it keeps talking over the user.
    assert canceled.t - t_speech < BARGE_IN_CANCEL_BOUND_S, (
        f"barge-in cancel {canceled.t - t_speech:.2f}s after the last speech frame"
    )
    completed = await ws.wait_for(COMPLETED, after=n, timeout=30)
    transcript = completed.data["transcript"]
    assert "天气" in transcript
    item = completed.data.get("item_id")
    # The app is never told to flush playback for a segment that began while
    # the answer was playing.
    assert not [
        e for e in ws.events[n : pos(ws, canceled)] if e.type == STARTED and e.data.get("item_id") == item
    ]

    done = await ws.wait_for("response.done", after=n, where=rid_not_in(gid), timeout=60)
    new = done.data["response_id"]
    assert done.data.get("status") == "completed"
    new_events = response_events(ws, new)
    assert pos(ws, canceled) < pos(ws, new_events[0]), "old answer canceled before the new one starts"
    assert any(e.type == AUDIO_DELTA for e in new_events)
    assert len(ws.of_type("response.canceled")) == 1
    assert_cleanly_canceled(ws, gid, canceled)
    assert_old_audio_gone(ws, canceled, new_response=True)
    assert_speech_like(pcm_of(ws, new), "明天北京晴，二十五度。")
    assert requests_with_user_text(fake_llm, transcript)
    await check_invariants(ws)


@pytest.mark.slow
async def test_full_duplex_short_noise_does_not_interrupt_answer(ws, fake_llm):
    """duplex-full-short-noise, duplex-full-no-started (frozen part: the answer
    continues; a ``failed`` for the noise is tolerated, not required)"""
    await open_session(ws, full_duplex=True)
    gid = await start_greeting(ws, MEDIUM_GREETING)
    n = ws.index()
    # 100 ms of the loudest syllable: far below the 250 ms minimum speech
    # and the barge-in threshold whatever the VAD's window alignment.
    await ws.append_pcm(silence(300) + clip("stop_tingyixia", 700, 800) + silence(1000))
    t_sent_all = time.monotonic()
    done = await ws.wait_for("response.done", after=n, where=rid_is(gid), timeout=60)
    assert done.data.get("status") == "completed"
    assert done.t > t_sent_all, "precondition: the noise was sent while the answer played"
    seen = [e.type for e in ws.events[n:]]
    assert "response.canceled" not in seen
    assert STARTED not in seen and COMPLETED not in seen, seen
    assert fake_llm.chat_requests() == []
    assert_speech_like(pcm_of(ws, gid), MEDIUM_GREETING)
    await check_invariants(ws)


@pytest.mark.slow
async def test_full_duplex_speech_outlasting_answer_becomes_normal_turn(ws, fake_llm):
    """duplex-segment-spans-response-end, duplex-full-no-started (frozen part:
    no started while the answer plays, one transcript, one new answer; the
    answer may play out, or be canceled once by the gateway for the speech)"""
    await open_session(ws, full_duplex=True)
    fake_llm.script(Reply(text="好的。"))
    gid = await start_greeting(ws, SHORT_GREETING)
    n = ws.index()
    speech = clip("weather", 860, 2480)
    t0 = time.monotonic()
    await ws.append_pcm(silence(200) + speech + speech + speech)
    t_speech_end = time.monotonic()
    await ws.append_pcm(silence(900))

    gend = await ws.wait_for(RESPONSE_END, after=n, where=rid_is(gid), timeout=30)
    if gend.type == "response.done":
        assert gend.data.get("status") == "completed"
        assert t0 + 0.5 < gend.t < t_speech_end - 0.5, (
            "precondition: the answer ended while the user was talking "
            f"(ended {gend.t - t0:.2f}s into {t_speech_end - t0:.2f}s of audio)"
        )
        assert_speech_like(pcm_of(ws, gid), SHORT_GREETING)
    else:
        # A gateway that barges in as soon as the speech is confirmed.
        assert_cleanly_canceled(ws, gid, gend)
        assert_old_audio_gone(ws, gend, new_response=True)
    completed = await ws.wait_for(COMPLETED, after=n, timeout=30)
    assert pos(ws, completed) > pos(ws, gend)
    assert "天气" in completed.data["transcript"]
    assert not [e for e in ws.events[n : pos(ws, gend)] if e.type == STARTED]
    done = await ws.wait_for("response.done", after=pos(ws, completed), where=rid_not_in(gid), timeout=60)
    assert done.data.get("status") == "completed"
    new = done.data["response_id"]
    await ws.quiet(0.5)
    # One segment, one transcript, one new answer.
    assert len([e for e in ws.events[n:] if e.type == COMPLETED]) == 1, [
        e.data.get("transcript") for e in ws.events[n:] if e.type == COMPLETED
    ]
    others = {e.data.get("response_id") for e in ws.events[n:] if e.type in RESPONSE_SCOPED} - {gid}
    assert others == {new}, others
    assert [e.data.get("response_id") for e in ws.of_type("response.canceled")] in ([], [gid])
    assert_speech_like(pcm_of(ws, new), "好的。")
    await check_invariants(ws)


@pytest.mark.parametrize("reason", ["barge_in", None], ids=["barge_in", "no_reason"])
async def test_full_duplex_app_barge_in_cancel_keeps_open_segment(ws, fake_llm, reason):
    """cancel-reason-barge-in-preserves (if the gateway already barged in on
    the speech, the app's cancel finds nothing active and is silent)"""
    await open_session(ws, full_duplex=True)
    # respond(), not script(): every request, speculative or not, gets this
    # answer, so the speech check below holds whichever one is served.
    fake_llm.respond(Reply(text="明天北京晴。"))
    gid = await start_greeting(ws, LONG_GREETING)
    n = ws.index()
    await ws.append_pcm(audio("weather") + silence(150))
    early = app_cancel_preempted(ws, n)

    fields: dict[str, Any] = {"response_id": gid}
    if reason:
        fields["reason"] = reason
    t_sent = await cancel(ws, **fields)
    if early is not None:
        canceled = early
    else:
        canceled = await ws.wait_for("response.canceled", after=n, timeout=5)
        assert canceled.t - t_sent < CANCEL_BOUND_S
    await ws.append_pcm(silence(900))

    completed = await ws.wait_for(COMPLETED, after=n, timeout=30)
    transcript = completed.data["transcript"]
    assert "北京" in transcript and "天气" in transcript, transcript
    done = await ws.wait_for("response.done", after=pos(ws, completed), where=rid_not_in(gid), timeout=60)
    assert done.data.get("status") == "completed"
    await ws.quiet(0.5)
    assert len([e for e in ws.events[n:] if e.type == COMPLETED]) == 1
    assert requests_with_user_text(fake_llm, transcript)
    assert len(ws.of_type("response.canceled")) == 1
    assert_cleanly_canceled(ws, gid, canceled)
    assert_old_audio_gone(ws, canceled, new_response=True)
    assert_speech_like(pcm_of(ws, done.data["response_id"]), "明天北京晴。")
    await check_invariants(ws)


@pytest.mark.parametrize("reason", ["client", "tap"])
@pytest.mark.slow
async def test_full_duplex_other_cancel_reasons_drop_open_segment(ws, fake_llm, reason):
    """cancel-reason-client-resets, cancel-reason-tap (active; if the gateway
    already barged in on the speech, the app's cancel finds nothing active,
    is silent, and still drops the segment)"""
    await open_session(ws, full_duplex=True)
    gid = await start_greeting(ws, LONG_GREETING)
    n = ws.index()
    await ws.append_pcm(audio("weather") + silence(150))
    early = app_cancel_preempted(ws, n)

    t_sent = await cancel(ws, reason=reason, response_id=gid)
    if early is not None:
        canceled = early
    else:
        canceled = await ws.wait_for("response.canceled", after=n, timeout=5)
        assert canceled.t - t_sent < CANCEL_BOUND_S
    await ws.append_pcm(silence(1200))
    await ws.quiet(1.5)
    asr = [(e.type, e.data.get("item_id")) for e in ws.events[n:] if e.type in TRANSCRIPTION]
    if early is None:
        assert asr == [], asr
    else:
        # Only an orphaned started (and its failed) once the answer is gone.
        assert not [e for e in ws.events[n : pos(ws, canceled)] if e.type in TRANSCRIPTION], asr
        assert {t for t, _ in asr} <= {STARTED, FAILED}, asr
    # No new response: everything response-scoped still belongs to the greeting.
    others = [e.type for e in ws.events[n:] if e.type.startswith("response.") and e.data.get("response_id") != gid]
    assert others == [], others
    assert len(ws.of_type("response.canceled")) == 1
    assert_cleanly_canceled(ws, gid, canceled)
    assert_old_audio_gone(ws, canceled, new_response=False)

    # The VAD is not stuck and the dropped speech does not leak into the next item.
    await assert_clean_follow_up_turn(ws, fake_llm)
    await check_invariants(ws)


# ---------------------------------------------------------------------------
# Stop phrases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "wav, marker",
    [("stop_tingyixia", "停一下"), ("stop_suffix", "不用讲了")],
)
async def test_stop_phrase_when_idle_stops_without_answer(session, fake_llm, wav, marker):
    """stop-idle, stop-phrase-matcher (a speculative LLM request for the
    phrase that the gateway aborts is tolerated)"""
    # Slow answers: a gateway that speculates on a partial transcript has
    # time to abort the request once the final is a stop phrase.
    fake_llm.respond(Reply(text=LONG_ANSWER, chunk_delay_s=0.15))
    n = session.index()
    await session.say(audio(wav))
    completed = await session.wait_for(COMPLETED, after=n, timeout=30)
    transcript = completed.data["transcript"]
    assert marker in transcript, transcript
    done = await session.wait_for("response.done", after=n, timeout=10)
    assert done.data.get("status") == "stopped"
    rid = done.data.get("response_id")
    assert isinstance(rid, str) and rid
    assert pos(session, done) > pos(session, completed)
    await session.quiet(1.0)
    assert [e.type for e in response_events(session, rid)] == ["response.done"]
    assert [e.type for e in session.events[n:] if e.type.startswith("response.")] == ["response.done"]
    await assert_never_answered(fake_llm, marker)
    await check_invariants(session)


async def test_stop_phrase_is_not_added_to_history(session, fake_llm):
    """stop-idle (nothing added to the conversation)"""
    n = session.index()
    await session.say(audio("stop_tingyixia"))
    completed = await session.wait_for(COMPLETED, after=n, timeout=30)
    stop_text = completed.data["transcript"]
    done = await session.wait_for("response.done", after=n, timeout=10)
    assert done.data.get("status") == "stopped"

    fake_llm.script(Reply(text="不客气。"))
    m = session.index()
    await session.say(audio("thanks"))
    turn = await session.wait_for(COMPLETED, after=m, timeout=30)
    done2 = await session.wait_for("response.done", after=m, timeout=60)
    assert done2.data.get("status") == "completed"
    reqs = requests_with_user_text(fake_llm, turn.data["transcript"])
    assert reqs
    dialog = [m_ for m_ in reqs[-1].messages if m_.get("role") != "system"]
    assert not [m_ for m_ in dialog if stop_text.strip("。") in str(m_.get("content"))], dialog
    await check_invariants(session)


async def test_short_non_stop_phrase_is_a_normal_turn(session, fake_llm):
    """stop-phrase-matcher (好吧 is not a stop command)"""
    # respond(), not script(): every request, speculative or not, gets this
    # answer, so the speech check below holds whichever one is served.
    fake_llm.respond(Reply(text="好的，那我们继续。"))
    n = session.index()
    await session.say(audio("not_stop_haoba"))
    completed = await session.wait_for(COMPLETED, after=n, timeout=30)
    transcript = completed.data["transcript"]
    assert "好吧" in transcript, transcript
    done = await session.wait_for("response.done", after=n, timeout=60)
    assert done.data.get("status") == "completed"
    assert [e for e in response_events(session, done.data["response_id"]) if e.type == TEXT_DELTA]
    assert requests_with_user_text(fake_llm, transcript)
    assert_speech_like(pcm_of(session, done.data["response_id"]), "好的，那我们继续。")
    await check_invariants(session)


async def test_full_duplex_spoken_stop_cancels_answer_without_new_turn(ws, fake_llm):
    """stop-gateway-barge-in (frozen part: one canceled, the transcript, no new
    answer; an extra ``response.done{stopped}`` with a new id is tolerated, so
    is a speculative LLM request for the phrase that the gateway aborts)"""
    await open_session(ws, full_duplex=True)
    fake_llm.respond(Reply(text=LONG_ANSWER, chunk_delay_s=0.15))
    gid = await start_greeting(ws, LONG_GREETING)
    n = ws.index()
    await ws.say(audio("stop_tingyixia"))
    canceled = await ws.wait_for("response.canceled", after=n, timeout=20)
    completed = await ws.wait_for(COMPLETED, after=n, timeout=30)
    transcript = completed.data["transcript"]
    assert "停一下" in transcript, transcript
    await ws.quiet(2.0)

    assert len(ws.of_type("response.canceled")) == 1
    assert_cleanly_canceled(ws, gid, canceled)
    assert_old_audio_gone(ws, canceled, new_response=False)
    after = ws.events[pos(ws, canceled) + 1 :]
    assert not [e.type for e in after if e.type in OUTPUT or e.type.startswith("response.output_")]
    for e in after:
        if e.type == "response.done":
            assert e.data.get("status") == "stopped" and e.data.get("response_id") != gid
    await assert_never_answered(fake_llm, "停一下")
    await check_invariants(ws)


async def test_full_duplex_stop_after_app_barge_in_cancel(ws, fake_llm):
    """stop-after-app-cancel (if the gateway already barged in on the speech,
    the app's cancel finds nothing active and is silent, and this becomes
    stop-gateway-barge-in: ``response.done{stopped}`` is then optional)"""
    await open_session(ws, full_duplex=True)
    fake_llm.respond(Reply(text=LONG_ANSWER, chunk_delay_s=0.15))
    gid = await start_greeting(ws, LONG_GREETING)
    n = ws.index()
    await ws.append_pcm(audio("stop_tingyixia") + silence(100))
    early = app_cancel_preempted(ws, n)

    t_sent = await cancel(ws, reason="barge_in", response_id=gid)
    if early is not None:
        canceled = early
    else:
        canceled = await ws.wait_for("response.canceled", after=n, timeout=5)
        assert canceled.t - t_sent < CANCEL_BOUND_S
    await ws.append_pcm(silence(900))
    completed = await ws.wait_for(COMPLETED, after=n, timeout=30)
    transcript = completed.data["transcript"]
    assert "停一下" in transcript, transcript
    if early is None:
        done = await ws.wait_for("response.done", after=pos(ws, completed), timeout=10)
        assert done.data.get("status") == "stopped"
    await ws.quiet(1.0)
    dones = [e for e in ws.events[pos(ws, completed) :] if e.type == "response.done"]
    assert len(dones) == 1 if early is None else len(dones) <= 1, [d.data for d in dones]
    for done in dones:
        assert done.data.get("status") == "stopped"
        rid = done.data.get("response_id")
        assert isinstance(rid, str) and rid and rid != gid
        assert [e.type for e in response_events(ws, rid)] == ["response.done"]
    assert len(ws.of_type("response.canceled")) == 1
    assert_cleanly_canceled(ws, gid, canceled)
    assert_old_audio_gone(ws, canceled, new_response=False)
    await assert_never_answered(fake_llm, "停一下")
    await check_invariants(ws)


# ---------------------------------------------------------------------------
# Full-duplex negotiation (kept last: the env case restarts the gateway)
# ---------------------------------------------------------------------------


def full_duplex_create(placement: str, value: Any) -> dict[str, Any]:
    """The app's session.create with ``full_duplex = value`` at ``placement``."""
    body = default_session()
    extension = default_extension()
    flag = {"input": {"full_duplex": value}}
    if placement == "extension":  # where the app puts it
        extension["audio"] = flag
    elif placement == "session.audio.input":
        body["audio"]["input"]["full_duplex"] = value
    elif placement == "session.extension":
        body["extension"] = {"audio": flag}
    else:
        raise ValueError(placement)
    return {"type": "session.create", "event_id": "bb_create", "session": body, "extension": extension}


async def voice_barges_in(ws: Ws) -> bool:
    """Speak weather.wav over a long greeting.  True: the gateway canceled the
    greeting for it in time and transcribed it (full duplex).  False: the
    greeting played on and the speech left no trace (half duplex)."""
    gid = await start_greeting(ws, LONG_GREETING)
    n = ws.index()
    t_speech = await ws.say(audio("weather"))
    deadline = t_speech + BARGE_IN_CANCEL_BOUND_S + 1.0
    try:
        await ws.wait_for(
            "response.canceled", after=n, where=rid_is(gid), timeout=max(0.1, deadline - time.monotonic())
        )
    except TimeoutError:
        await ws.quiet(max(0.0, deadline - time.monotonic()))
        asr = [e.type for e in ws.events[n:] if e.type in TRANSCRIPTION]
        assert asr == [], f"half duplex, yet the speech was processed: {asr}"
        others = [e.type for e in ws.events[n:] if e.type.startswith("response.") and e.data.get("response_id") != gid]
        assert others == [], others
        assert not [e for e in response_events(ws, gid) if e.type in RESPONSE_END], "precondition: the greeting still plays"
        return False
    completed = await ws.wait_for(COMPLETED, after=n, timeout=30)
    assert "天气" in completed.data["transcript"], completed.data
    return True


@pytest.mark.parametrize(
    "placement, value, full_duplex",
    [
        ("extension", True, True),
        ("session.audio.input", True, True),
        ("session.extension", True, True),
        ("extension", "true", True),
        ("extension", 1, True),
        ("extension", False, False),
    ],
    ids=["app_extension", "session_audio_input", "session_extension", "string_true", "number_1", "false"],
)
async def test_full_duplex_negotiation(ws, placement, value, full_duplex):
    """ext-full-duplex-negotiation: a truthy ``full_duplex`` in any of the
    places a client may put it turns voice barge-in on; ``false`` keeps the
    default half duplex."""
    n = ws.index()
    await ws.send(full_duplex_create(placement, value))
    await ws.wait_for("session.created", after=n, timeout=20)
    assert await voice_barges_in(ws) is full_duplex
    await check_invariants(ws)


@pytest.mark.xdist_group("mixed", last=True)
async def test_full_duplex_forced_by_env(start_gateway):
    """ext-full-duplex-negotiation: ``ECHOBRIDGE_FULL_DUPLEX=1`` turns full
    duplex on for a client that does not advertise it."""
    gw = start_gateway(MIXED_SETTINGS_2)
    client = await Ws.connect(gw)
    try:
        await client.session_create()
        assert await voice_barges_in(client)
        await check_invariants(client)
    finally:
        await client.close()
