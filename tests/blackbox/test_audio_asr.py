"""Black-box contract: audio input, VAD endpointing and ASR events.

What a client can rely on when it streams microphone audio:

* ``input_audio_buffer.append`` carries base64 PCM16LE 16 kHz mono in chunks of
  any size; appends are never acknowledged and bad payloads are ignored.
* The server VAD alone ends a user turn, driven only by received audio.
* Per user segment the client sees ``...transcription.started`` and then
  exactly one ``...completed`` (item_id, transcript, language) or
  ``...failed`` (item_id, error).  No partial transcripts, no speech_* events.
* A completed transcript yields exactly one visible LLM turn whose last user
  message equals the transcript, even when the gateway speculated earlier.

The gateway runs the deployment VAD/ASR (Silero, Qwen3-ASR), so transcripts
are compared after stripping punctuation, with some tolerance for ASR variance.
"""

from __future__ import annotations

import array
import asyncio
import base64
import difflib
import json
import re
import threading
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from .harness import MIXED_SETTINGS, MIXED_SETTINGS_2, FakeLLM, RecordedRequest, Reply, Ws, default_session, load_pcm16k, silence

STARTED = "conversation.item.input_audio_transcription.started"
COMPLETED = "conversation.item.input_audio_transcription.completed"
FAILED = "conversation.item.input_audio_transcription.failed"
ASR_TERMINAL = (COMPLETED, FAILED)

QUESTION = "blackbox-audio/question.wav"  # 你好呀，今天过得怎么样？
WEATHER = "blackbox-audio/weather.wav"  # 明天北京的天气怎么样？
STORY = "blackbox-audio/story.wav"  # 8.6 s request
THANKS = "blackbox-audio/thanks.wav"  # 谢谢你。
HOTWORD = "blackbox-audio/hotword.wav"  # 溟月，你还记得小鲸鱼吗？
STOP = "blackbox-audio/stop_tingyixia.wav"  # 停一下。

QUESTION_TEXT = "你好呀今天过得怎么样"
WEATHER_TEXT = "明天北京的天气怎么样"
THANKS_TEXT = "谢谢你"
STORY_TEXT = "给我讲一个小故事吧最好是关于一只小猫在下雨天找回家的路的故事要温暖一点结尾要开心"

# Generous: real ASR on a GPU shared with TTS (and other test runs).
ASR_TIMEOUT_S = 30
TURN_TIMEOUT_S = 60


# ---------------------------------------------------------------------------
# helpers (local to this file)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def pcm(name: str) -> bytes:
    return load_pcm16k(name)


def cut(data: bytes, start_ms: int, end_ms: int | None = None) -> bytes:
    """Slice 16 kHz PCM16 by milliseconds."""
    return data[32 * start_ms : (32 * end_ms if end_ms is not None else None)]


def scale(data: bytes, gain: float) -> bytes:
    return array.array("h", (int(s * gain) for s in array.array("h", data))).tobytes()


def norm(text: str) -> str:
    """Drop whitespace and punctuation (ASCII and CJK) for transcript compares."""
    return re.sub(r"[\s\W_]+", "", text or "")


def similar(transcript: str, expected: str) -> float:
    return difflib.SequenceMatcher(None, norm(transcript), norm(expected)).ratio()


def assert_transcript(transcript: str, expected: str, min_ratio: float = 0.8) -> None:
    ratio = similar(transcript, expected)
    assert ratio >= min_ratio, f"transcript {transcript!r} vs expected {expected!r} (ratio {ratio:.2f})"


def first_voiced_ms(data: bytes, rms: float = 500.0) -> int:
    """Offset of the first 20 ms frame whose RMS reaches ``rms``."""
    samples = array.array("h", data)
    for start in range(0, len(samples), 320):
        frame = samples[start : start + 320]
        if frame and (sum(s * s for s in frame) / len(frame)) ** 0.5 >= rms:
            return start // 16
    raise AssertionError("no voiced frame")


def pos(ws: Ws, event: Any) -> int:
    for i, e in enumerate(ws.events):
        if e is event:
            return i
    raise AssertionError("event not recorded")


def asr_types(ws: Ws, after: int = 0) -> list[str]:
    return [e.type for e in ws.events[after:] if e.type.startswith("conversation.item.input_audio_transcription.")]


async def create_session(ws: Ws, asr_extra: dict[str, Any] | None = None, where: str = "event") -> dict[str, Any]:
    """session.create with ``extension.asr.extra`` at event level or inside ``session``."""
    body = default_session()
    event: dict[str, Any] = {"type": "session.create", "event_id": "bb_create", "session": body}
    if asr_extra is not None:
        extension = {"asr": {"extra": asr_extra}}
        if where == "event":
            event["extension"] = extension
        else:
            body["extension"] = extension
    await ws.send(event)
    created = await ws.wait_for("session.created", timeout=20)
    # Let any event that belongs to session creation arrive before a test
    # starts counting "nothing happened" windows.
    await asyncio.sleep(0.3)
    return created.data


async def settle(ws: Ws) -> int:
    await asyncio.sleep(0.3)
    return ws.index()


async def send_audio(ws: Ws, data: bytes, **fields: Any) -> None:
    await ws.send({"type": "input_audio_buffer.append", "audio": base64.b64encode(data).decode(), **fields})


async def turn(ws: Ws, audio: bytes, *, tail_silence_ms: int = 900) -> tuple[Any, Any, float]:
    """Speak one utterance; return (started, completed, last speech-frame time)."""
    n = ws.index()
    t_last = await ws.say(audio, tail_silence_ms)
    completed = await ws.wait_for(COMPLETED, after=n, timeout=ASR_TIMEOUT_S)
    started = await ws.wait_for(STARTED, after=n, timeout=1)
    return started, completed, t_last


# Distinct short replies, handed out per distinct last user message.
TAGGED_REPLIES = ("嗯。", "好的。", "行啊。", "对呀。", "是吗？", "明白了。", "可以。", "知道了。")


def answer_each_text(fake_llm: FakeLLM) -> dict[str, str]:
    """Answer chat requests by their last user message: each distinct message
    gets its own reply, so the reply text the client sees tells which request
    it came from.  A gateway may speculate (and abort, or let finish) requests
    for a partial transcript, or repeat one; none of that is visible, but a
    reply to a partial transcript reaching the client is.  Returns the live
    message -> reply table."""
    table: dict[str, str] = {}
    lock = threading.Lock()

    def route(req: RecordedRequest) -> Reply:
        key = req.last_user_text()
        with lock:
            if key not in table:
                table[key] = TAGGED_REPLIES[len(table) % len(TAGGED_REPLIES)]
            return Reply(text=table[key])

    fake_llm.respond(route)
    return table


def reply_text(ws: Ws, after: int) -> str:
    return "".join(
        str(e.data.get("delta", "")) for e in ws.events[after:] if e.type == "response.output_text.delta"
    )


def answered_requests(
    ws: Ws, after: int, fake_llm: FakeLLM, table: dict[str, str], transcript: str
) -> list[RecordedRequest]:
    """Assert that the reply text the client got after event ``after`` is the
    answer to the chat requests whose last user message is the final
    ``transcript``; return those requests (oldest first, since the fake LLM's
    last reset: speak that text once per test)."""
    chats = fake_llm.chat_requests()
    carrying = [r for r in chats if r.last_user_text() == transcript]
    assert carrying, f"no chat request carries {transcript!r}: {[r.last_user_text() for r in chats]}"
    text = reply_text(ws, after)
    assert text == table[transcript], (
        f"client got reply {text!r}; the request with the final transcript was answered "
        f"{table[transcript]!r} (all: {table})"
    )
    return carrying


# ---------------------------------------------------------------------------
# endpointing -> completed -> one LLM turn
# ---------------------------------------------------------------------------


@pytest.mark.realtime
async def test_endpoint_emits_started_then_completed_then_one_turn(session, fake_llm):
    """vad-endpoint-to-completed, asr-completed-language

    Speech followed by silence: started, then completed{item_id, transcript,
    language:'zh'} shortly after the speech ends, then the response.  The one
    response answers a chat request whose last user message is the transcript
    (how many requests the gateway made, e.g. speculative ones it dropped, is
    not frozen).
    """
    table = answer_each_text(fake_llm)
    n = await settle(session)
    started, completed, t_last = await turn(session, pcm(QUESTION))

    assert isinstance(started.data.get("item_id"), str) and started.data["item_id"]
    assert completed.data["item_id"] == started.data["item_id"]
    assert pos(session, started) < pos(session, completed)
    assert {"item_id", "transcript", "language"} <= set(completed.data)
    transcript = completed.data["transcript"]
    assert transcript == transcript.strip() and transcript
    assert_transcript(transcript, QUESTION_TEXT)
    assert completed.data["language"] == "zh"
    # Endpoint (500 ms of silence) plus ASR; a correct faster engine is fine.
    assert completed.t - t_last < 3.0, f"completed {completed.t - t_last:.2f}s after speech end"

    done = await session.wait_done(after=n, timeout=TURN_TIMEOUT_S)
    assert done.type == "response.done" and done.data.get("status") == "completed"
    # Nothing of the response precedes the transcript.
    first_response = min(i for i, e in enumerate(session.events) if i >= n and e.type.startswith("response."))
    assert first_response > pos(session, completed)
    assert asr_types(session, n) == [STARTED, COMPLETED]
    assert session.types()[n:].count("response.done") == 1
    answered_requests(session, n, fake_llm, table, transcript)


async def test_llm_request_starts_no_later_than_completed(session, fake_llm):
    """spec-llm-before-endpoint, spec-asr-early

    The LLM request for a turn is sent from the transcript without waiting for
    anything else (the Python gateway even starts it speculatively before the
    endpoint).  No response event reaches the client before completed, and the
    one response answers the request that carries the transcript.  (Requests
    for partial transcripts the gateway speculated on and dropped are not
    frozen.)
    """
    table = answer_each_text(fake_llm)
    n = await settle(session)
    _, completed, _ = await turn(session, pcm(WEATHER))
    transcript = completed.data["transcript"]
    assert_transcript(transcript, WEATHER_TEXT)
    await session.wait_done(after=n, timeout=TURN_TIMEOUT_S)

    first = answered_requests(session, n, fake_llm, table, transcript)[0]
    assert first.t <= completed.t + 0.3, f"chat POST {first.t - completed.t:.3f}s after completed"
    for e in session.events[n : pos(session, completed)]:
        assert not e.type.startswith("response."), f"{e.type} before completed"


async def test_first_syllable_is_not_clipped(session, fake_llm):
    """vad-silero-pre-roll

    In these fixtures the VAD fires 140-260 ms after the first voiced frame;
    the audio before that point is kept, so each transcript starts with the
    first word that was spoken.
    """
    for name, text, head in ((QUESTION, QUESTION_TEXT, "你好"), (THANKS, THANKS_TEXT, "谢谢")):
        fake_llm.script(Reply(text="嗯。"))
        n = session.index()
        _, completed, _ = await turn(session, pcm(name))
        transcript = completed.data["transcript"]
        assert_transcript(transcript, text)
        assert norm(transcript).startswith(head), transcript
        await session.wait_done(after=n, timeout=TURN_TIMEOUT_S)


@pytest.mark.realtime
@pytest.mark.slow
async def test_started_is_prompt_and_quiet_speech_is_detected(session, fake_llm):
    """vad-silero-start-thresholds

    started arrives soon after the first voiced frame is sent (never while
    only digital silence has been sent), and speech 20 dB below the fixture
    level still opens a segment and is transcribed while idle.
    """
    audio = pcm(QUESTION)
    onset_ms = first_voiced_ms(audio)
    lead_ms = 300  # the fixture's digital-silence lead
    n = await settle(session)
    t0 = time.monotonic()
    await session.say(audio)
    started = await session.wait_for(STARTED, after=n, timeout=ASR_TIMEOUT_S)
    assert started.t - t0 > lead_ms / 1000, "started before any speech was sent"
    assert started.t - (t0 + onset_ms / 1000) < 0.8, f"started {started.t - t0 - onset_ms / 1000:.2f}s after onset"
    await session.wait_for(COMPLETED, after=n, timeout=ASR_TIMEOUT_S)
    await session.wait_done(after=n, timeout=TURN_TIMEOUT_S)

    n = session.index()
    _, completed, _ = await turn(session, scale(audio, 0.1))
    assert_transcript(completed.data["transcript"], QUESTION_TEXT)
    await session.wait_done(after=n, timeout=TURN_TIMEOUT_S)


# ---------------------------------------------------------------------------
# what the client sees during speech
# ---------------------------------------------------------------------------


@pytest.mark.realtime
@pytest.mark.slow
async def test_no_partials_or_speech_events_during_long_utterance(session, fake_llm):
    """asr-no-partials, spec-asr-early, audio-append-encoding

    An 8.6 s request with internal pauses: between started and completed the
    client receives nothing (no transcription deltas, no
    input_audio_buffer.speech_* / committed events, no per-append ack), and
    the whole request is one item.
    """
    fake_llm.script(Reply(text="好呀。"))
    n = await settle(session)
    started, completed, _ = await turn(session, pcm(STORY))
    assert session.events[pos(session, started) + 1 : pos(session, completed)] == []
    assert session.events[n : pos(session, started)] == []
    assert_transcript(completed.data["transcript"], STORY_TEXT, 0.75)
    await session.wait_done(after=n, timeout=TURN_TIMEOUT_S)
    await session.quiet(0.5)

    types = session.types()[n:]
    assert types.count(STARTED) == 1 and types.count(COMPLETED) == 1 and FAILED not in types
    assert not [t for t in types if t.startswith("input_audio_buffer.")]
    assert "conversation.item.input_audio_transcription.delta" not in types
    assert types.count("response.done") == 1
    assert fake_llm.chat_requests()[-1].last_user_text() == completed.data["transcript"]


async def test_zero_frames_never_create_asr_events(session, fake_llm):
    """audio-zero-frames, audio-append-encoding

    A muted microphone (all-zero PCM) streamed for 4 s produces no event at
    all: no started, no completed/failed, no ack, no LLM request.
    """
    n = await settle(session)
    await session.append_pcm(silence(4000))
    await asyncio.sleep(1.0)
    assert session.events[n:] == []
    assert not session.closed.is_set()
    assert fake_llm.chat_requests() == []


async def test_appends_of_any_chunk_size_are_accepted(session, fake_llm):
    """audio-append-encoding

    Chunk boundaries carry no meaning: the same utterance sent in irregular
    10-100 ms appends is endpointed and transcribed like 20 ms frames.
    """
    fake_llm.script(Reply(text="嗯。"))
    n = await settle(session)
    audio = pcm(QUESTION) + silence(900)
    sizes_ms = (10, 40, 100, 60, 20, 30)
    start = time.monotonic()
    off = 0
    sent_ms = 0
    i = 0
    while off < len(audio):
        step = 32 * sizes_ms[i % len(sizes_ms)]
        await send_audio(session, audio[off : off + step])
        sent_ms += len(audio[off : off + step]) // 32
        off += step
        i += 1
        delay = start + sent_ms / 1000 - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
    completed = await session.wait_for(COMPLETED, after=n, timeout=ASR_TIMEOUT_S)
    assert_transcript(completed.data["transcript"], QUESTION_TEXT)
    await session.wait_done(after=n, timeout=TURN_TIMEOUT_S)
    assert asr_types(session, n) == [STARTED, COMPLETED]


async def test_bad_audio_payloads_are_ignored(session, fake_llm):
    """audio-append-encoding

    An empty or undecodable ``audio`` string is dropped silently: no error
    (the app treats error as fatal), no close, and the next utterance works.
    """
    n = await settle(session)
    for bad in ("", "!!!", "@@@@", "abc"):
        await session.send({"type": "input_audio_buffer.append", "audio": bad})
    await asyncio.sleep(1.0)
    assert session.events[n:] == []
    assert not session.closed.is_set()

    fake_llm.script(Reply(text="不客气。"))
    _, completed, _ = await turn(session, pcm(THANKS))
    assert_transcript(completed.data["transcript"], THANKS_TEXT, 0.6)
    await session.wait_done(after=n, timeout=TURN_TIMEOUT_S)
    assert "error" not in session.types()


# ---------------------------------------------------------------------------
# turn boundaries come from received audio only
# ---------------------------------------------------------------------------


@pytest.mark.slow
async def test_client_commit_and_clear_do_not_end_or_drop_the_turn(session, fake_llm):
    """audio-no-client-commit

    input_audio_buffer.commit / clear are not part of the protocol: they
    neither end the user turn nor discard buffered speech, and they are not
    answered.  The turn ends when the server VAD hears the silence.
    """
    fake_llm.script(Reply(text="嗯。"))
    n = await settle(session)
    await session.append_pcm(pcm(QUESTION))
    await session.send({"type": "input_audio_buffer.commit"})
    await session.send({"type": "input_audio_buffer.clear"})
    await asyncio.sleep(2.5)
    assert asr_types(session, n) == [STARTED]
    assert not [e.type for e in session.events[n:] if e.type.startswith("response.") or e.type == "error"]
    assert fake_llm.chat_requests() == []

    await session.append_pcm(silence(900))
    completed = await session.wait_for(COMPLETED, after=n, timeout=ASR_TIMEOUT_S)
    assert_transcript(completed.data["transcript"], QUESTION_TEXT)
    await session.wait_done(after=n, timeout=TURN_TIMEOUT_S)


@pytest.mark.slow
async def test_endpoint_is_driven_by_received_audio_not_wall_clock(session, fake_llm):
    """vad-no-wallclock

    If the client stops sending in the middle of speech, no endpoint fires no
    matter how long it waits; once silence frames arrive the turn completes.
    """
    fake_llm.script(Reply(text="嗯。"))
    n = await settle(session)
    await session.append_pcm(pcm(WEATHER))
    await asyncio.sleep(3.0)
    assert asr_types(session, n) == [STARTED]
    assert fake_llm.chat_requests() == []

    t_resume = time.monotonic()
    await session.append_pcm(silence(900))
    completed = await session.wait_for(COMPLETED, after=n, timeout=ASR_TIMEOUT_S)
    assert completed.t > t_resume
    assert_transcript(completed.data["transcript"], WEATHER_TEXT)
    await session.wait_done(after=n, timeout=TURN_TIMEOUT_S)


async def test_short_blip_fails_as_empty_speech_without_llm(session, fake_llm):
    """vad-min-speech-empty

    A burst of speech shorter than the minimum (the first ~120 ms of "停")
    opens a segment and ends with failed{error:'empty speech'} for the same
    item: no completed, no response, no LLM request.
    """
    n = await settle(session)
    await session.say(cut(pcm(STOP), 0, 780), 1500)
    failed = await session.wait_for(FAILED, after=n, timeout=ASR_TIMEOUT_S)
    started = await session.wait_for(STARTED, after=n, timeout=1)
    assert failed.data["item_id"] == started.data["item_id"]
    assert failed.data["error"] == "empty speech"
    await session.quiet(1.5)
    assert asr_types(session, n) == [STARTED, FAILED]
    assert not [e.type for e in session.events[n:] if e.type.startswith("response.") or e.type == "error"]
    assert fake_llm.chat_requests() == []


async def test_short_word_is_carried_into_the_next_utterance(session, fake_llm):
    """vad-silero-short-carry

    A lone short word ("停", too short to be a turn on its own), a 600 ms
    pause, then a full sentence: the word is not lost.  The client gets one
    completed, whose transcript holds 停 followed by the sentence, and one
    answer to it.  How the short burst is reported (its own failed item, or
    folded into the next item) is not frozen; every started item gets at most
    one completed/failed, after its started.
    """
    table = answer_each_text(fake_llm)
    n = await settle(session)
    audio = cut(pcm(STOP), 0, 780) + silence(600) + cut(pcm(QUESTION), 500)
    await session.say(audio)
    completed = await session.wait_for(COMPLETED, after=n, timeout=ASR_TIMEOUT_S)
    await session.wait_done(after=n, timeout=TURN_TIMEOUT_S)
    await session.quiet(1.0)

    events = session.events[n:]
    started_at = {e.data.get("item_id"): i for i, e in enumerate(events) if e.type == STARTED}
    assert len(started_at) == sum(e.type == STARTED for e in events), "item_id reused by two started"
    terminal_ids = []
    for i, e in enumerate(events):
        if e.type in ASR_TERMINAL:
            item_id = e.data.get("item_id")
            assert item_id in started_at and started_at[item_id] < i, f"{e.type} for an item not started: {e.data}"
            terminal_ids.append(item_id)
    assert len(terminal_ids) == len(set(terminal_ids)), f"an item got two completed/failed: {asr_types(session, n)}"
    assert [e for e in events if e.type == COMPLETED] == [completed], asr_types(session, n)

    transcript = norm(completed.data["transcript"])
    assert "停" in transcript, completed.data["transcript"]
    rest = transcript[transcript.index("停") + 1 :]
    assert similar(rest, QUESTION_TEXT) >= 0.8, completed.data["transcript"]
    assert session.types()[n:].count("response.done") == 1
    answered_requests(session, n, fake_llm, table, completed.data["transcript"])


async def test_item_ids_are_unique_and_shared_by_started_and_terminal(session, fake_llm):
    """vad-item-id-global

    Each user segment has a non-empty item_id that its started and its single
    completed/failed share; consecutive segments get different ids.  (The
    numbering scheme and whether ids restart per session are not frozen.)
    """
    ids = []
    for name in (THANKS, WEATHER, QUESTION):
        fake_llm.script(Reply(text="嗯。"))
        n = session.index()
        started, completed, _ = await turn(session, pcm(name))
        assert isinstance(started.data["item_id"], str) and started.data["item_id"]
        assert completed.data["item_id"] == started.data["item_id"]
        ids.append(started.data["item_id"])
        await session.wait_done(after=n, timeout=TURN_TIMEOUT_S)
    assert len(set(ids)) == len(ids), ids
    for item_id in ids:
        terminal = [e for e in session.events if e.type in ASR_TERMINAL and e.data.get("item_id") == item_id]
        assert len(terminal) == 1


# ---------------------------------------------------------------------------
# speculation never leaks
# ---------------------------------------------------------------------------


async def test_speech_resumed_after_a_pause_is_one_turn(session, fake_llm):
    """spec-cancel-on-resume, spec-asr-early, spec-llm-before-endpoint

    The user pauses ~450 ms (shorter than the 500 ms endpoint, long enough for
    the gateway to start speculative ASR/LLM) and goes on.  The client sees one
    item and one response for the whole sentence; the LLM request that is
    answered carries the full transcript, and the next turn's history holds it
    exactly once, with no trace of the speculative half.
    """
    fake_llm.script(Reply(text="嗯。"), Reply(text="嗯。"), Reply(text="嗯。"))
    n = await settle(session)
    audio = pcm(QUESTION) + silence(150) + cut(pcm(WEATHER), 300)
    started, completed, _ = await turn(session, audio)
    first = completed.data["transcript"]
    assert_transcript(first, QUESTION_TEXT + WEATHER_TEXT)
    await session.wait_done(after=n, timeout=TURN_TIMEOUT_S)
    await session.quiet(0.5)
    assert asr_types(session, n) == [STARTED, COMPLETED]
    assert session.types()[n:].count("response.done") == 1
    assert fake_llm.chat_requests()[-1].last_user_text() == first

    n = session.index()
    _, completed2, _ = await turn(session, pcm(THANKS))
    second = completed2.data["transcript"]
    await session.wait_done(after=n, timeout=TURN_TIMEOUT_S)
    request = fake_llm.chat_requests()[-1]
    assert request.last_user_text() == second
    users = [m.get("content") for m in request.messages if m.get("role") == "user"]
    assert users == [first, second], users


@pytest.mark.realtime
@pytest.mark.slow
async def test_speech_start_warms_the_llm_connection(session, fake_llm):
    """vad-start-llm-prewarm

    After a 7 s pause during which the LLM upstream dropped its idle
    keep-alive connections, the next voice turn does not pay connection setup
    on the chat request whose answer reaches the client: every chat request
    with the turn's transcript that the gateway did not abort rides an
    upstream connection opened at least 100 ms before it (a connection opened
    for the request comes up within milliseconds of it: measured 1 ms with
    ECHOBRIDGE_LLM_PREWARM=0).  Requests the gateway aborted (speculation it
    dropped) are invisible to the client and carry no constraint.  How the
    connection is warmed (a GET .../models, a bare connect, ...) is not
    frozen, nor any warm-up rate limit shorter than the pause.
    """
    table = answer_each_text(fake_llm)
    await session.append_pcm(silence(7000))
    fake_llm.disconnect_all()
    t_drop = time.monotonic()
    await session.append_pcm(silence(300))
    n = session.index()
    _, completed, _ = await turn(session, pcm(QUESTION))
    await session.wait_done(after=n, timeout=TURN_TIMEOUT_S)
    carrying = answered_requests(session, n, fake_llm, table, completed.data["transcript"])
    # Let any request still open end (aborted or answered) before sorting;
    # the fake updates the recorded requests in place.
    deadline = time.monotonic() + 5.0
    while any(r.ended_at is None for r in carrying) and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    served = [r for r in carrying if not r.aborted]
    assert served, f"every chat request with the final transcript was aborted: {[(r.conn_id, r.aborted) for r in carrying]}"
    conns = {c.conn_id: c for c in fake_llm.connections()}
    for req in served:
        conn = conns[req.conn_id]
        assert conn.opened_at > t_drop, "chat request on a connection the upstream had closed"
        assert req.t - conn.opened_at >= 0.1, (
            f"upstream connection opened {req.t - conn.opened_at:.3f}s before the chat request "
            f"({req.t - completed.t:+.3f}s from completed)"
        )


# ---------------------------------------------------------------------------
# hotwords (gateways with other default hotwords: restarts from here on)
# ---------------------------------------------------------------------------


# Gateway-wide default hotwords for the steering cases: none (only the session
# value can steer the ASR), or a default holding 溟月 (clearing it is observable).
NO_DEFAULT_HOTWORDS = MIXED_SETTINGS
DEFAULT_HOTWORDS = MIXED_SETTINGS_2
MIXED = pytest.mark.xdist_group("mixed")
MIXED_LAST = pytest.mark.xdist_group("mixed", last=True)
_plain_hotword: dict[str, str] = {}


async def plain_hotword_transcript(start_gateway: Any) -> str:
    """The HOTWORD fixture as transcribed with no hotwords at all (once per run)."""
    if "transcript" not in _plain_hotword:
        client = await Ws.connect(start_gateway(NO_DEFAULT_HOTWORDS))
        try:
            await create_session(client)
            n = client.index()
            _, completed, _ = await turn(client, pcm(HOTWORD))
            await client.wait_done(after=n, timeout=TURN_TIMEOUT_S)
            _plain_hotword["transcript"] = completed.data["transcript"]
        finally:
            await client.close()
    return _plain_hotword["transcript"]


@pytest.mark.parametrize(
    ("where", "extra", "expect_hotword"),
    [
        pytest.param("event", {"hotwords": ["溟月", "小鲸鱼"]}, True, marks=MIXED),
        pytest.param("session", {"hotwords": "溟月|小鲸鱼"}, True, marks=MIXED),
        pytest.param("event", {"context": "专有名词：溟月、小鲸鱼"}, True, marks=MIXED),
        pytest.param("event", {"hotwords": ""}, False, marks=MIXED_LAST),
        pytest.param("session", {"hotwords": []}, False, marks=MIXED_LAST),
    ],
    ids=["event-list", "session-string", "event-context", "event-empty-string", "session-empty-list"],
)
async def test_session_hotwords_steer_recognition(start_gateway, fake_llm, where, extra, expect_hotword):
    """ext-asr-hotwords-context

    extension.asr.extra (at event level or inside ``session``) sets the ASR
    hotwords/context for the session.  The fixture says "溟月", which plain
    Qwen3-ASR hears as "明月".  On a gateway with no default hotwords
    (ECHOBRIDGE_ASR_HOTWORDS empty), 溟月 in the session hotwords (list or
    delimited string) or in a context string gets it recognized.  On a gateway
    whose default hotwords hold 溟月, an explicit empty value clears them for
    the session.  Every case is skipped when the target's ASR already hears
    溟月 with no hotwords at all: then neither steering nor clearing can be
    observed, and a gateway that ignores the session hotwords would pass.
    """
    plain = await plain_hotword_transcript(start_gateway)
    if "溟月" in plain:
        pytest.skip(f"ASR hears 溟月 without hotwords ({plain!r}); steering not observable")
    client = await Ws.connect(start_gateway(NO_DEFAULT_HOTWORDS if expect_hotword else DEFAULT_HOTWORDS))
    try:
        await create_session(client, extra, where)
        fake_llm.reset(Reply(text="记得。"))
        n = client.index()
        _, completed, _ = await turn(client, pcm(HOTWORD))
        transcript = completed.data["transcript"]
        assert "你还记得" in norm(transcript), transcript
        if expect_hotword:
            assert "溟月" in transcript, transcript
        else:
            assert "溟月" not in transcript, transcript
        await client.wait_done(after=n, timeout=TURN_TIMEOUT_S)
        assert fake_llm.chat_requests()[-1].last_user_text() == transcript
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# empty and echoed ASR results (fault-injected ASR worker; gateway restarts)
# ---------------------------------------------------------------------------


async def test_empty_transcript_fails_and_never_completes(start_gateway, empty_asr, fake_llm):
    """asr-empty-transcript (PLAN §4.6 #1)

    Speech whose ASR result is empty ends with failed{error:'empty speech'}
    for the started item and never with completed (the app would sit in
    THINKING on an empty completed): no response, no error, no LLM request,
    and the session stays open.  Needs a target that sends ASR to
    ECHOBRIDGE_ASR_URL (the harness's EmptyASR stub), or one that reports the
    test-only ECHOBRIDGE_FAULT_INJECT=asr_empty (the C++ server); skipped
    otherwise.
    """
    gw = start_gateway({"ECHOBRIDGE_ASR_URL": empty_asr.url, "ECHOBRIDGE_FAULT_INJECT": "asr_empty"})
    client = await Ws.connect(gw)
    try:
        await create_session(client)
        n = client.index()
        before = empty_asr.transcribe_requests
        await client.say(pcm(QUESTION), 1500)
        terminal = await client.wait_for(ASR_TERMINAL, after=n, timeout=ASR_TIMEOUT_S)
        if empty_asr.transcribe_requests == before and gw.fault_inject() != "asr_empty":
            pytest.skip("the target neither sends ASR to ECHOBRIDGE_ASR_URL nor reports ECHOBRIDGE_FAULT_INJECT=asr_empty")
        assert terminal.type == FAILED, terminal.data
        started = await client.wait_for(STARTED, after=n, timeout=1)
        assert terminal.data["item_id"] == started.data["item_id"]
        assert terminal.data["error"] == "empty speech"
        await client.quiet(1.5)
        assert asr_types(client, n) == [STARTED, FAILED]
        assert not [e.type for e in client.events[n:] if e.type.startswith("response.") or e.type == "error"]
        assert fake_llm.chat_requests() == []
        assert not client.closed.is_set()
    finally:
        await client.close()


def _asr_prompt(headers: Any, body: bytes) -> str:
    """The context prompt of one ASR request: the qwen3 worker's base64
    ``X-ASR-Context`` header, or the ``prompt`` field of a vLLM multipart
    transcription upload."""
    encoded = headers.get("X-ASR-Context")
    if encoded:
        try:
            return base64.b64decode(encoded).decode("utf-8").strip()
        except ValueError:
            return ""
    match = re.search(r'boundary="?([^";]+)"?', headers.get("Content-Type", ""))
    if not match:
        return ""
    for part in body.split(b"--" + match.group(1).encode()):
        head, sep, value = part.partition(b"\r\n\r\n")
        if sep and re.search(rb'\bname="prompt"', head):
            if value.endswith(b"\r\n"):
                value = value[:-2]
            return value.decode("utf-8", "replace").strip()
    return ""


class PromptEchoASR:
    """An ASR worker stub that answers every transcription with the context
    prompt it was sent (plus "。"), the way Qwen3-ASR echoes its prompt on
    noise or near-silence: on the deployment's vLLM worker, white noise, a
    hum and 0.5 s of silence all come back as the verbatim prompt, e.g.
    "专有名词：溟月、小鲸鱼、大肥鱼、星星。".

    Local to this file (the harness only has EmptyASR).  Injected through
    ``ECHOBRIDGE_ASR_URL``; speaks the vLLM API (``GET /health``, multipart
    ``POST /v1/audio/transcriptions`` -> ``{"text"}``) and the qwen3 worker
    API (``GET /healthz``, ``POST /v1/transcribe`` with ``X-ASR-Context``).
    ``prompted`` counts transcriptions that carried a prompt: a target that
    runs ASR elsewhere, or sends no prompt, cannot be faulted this way.
    """

    def __init__(self) -> None:
        outer = self
        self._lock = threading.Lock()
        self.prompted = 0

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def _body(self) -> bytes:
                if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
                    data = b""
                    while True:
                        size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                        if size == 0:
                            while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                                pass
                            return data
                        data += self.rfile.read(size)
                        self.rfile.readline()
                return self.rfile.read(int(self.headers.get("Content-Length") or 0))

            def _json(self, obj: Any) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path.split("?")[0].rstrip("/") == "/healthz":
                    self._json({"ok": True})
                    return
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                prompt = _asr_prompt(self.headers, self._body())
                if prompt:
                    with outer._lock:
                        outer.prompted += 1
                text = prompt + "。" if prompt else ""
                if self.path.split("?")[0].rstrip("/").endswith("/v1/transcribe"):
                    self._json({"text": text, "language": "Chinese", "latency_ms": 1.0})
                else:
                    self._json({"text": text})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, name="prompt-echo-asr", daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture(scope="module")
def prompt_echo_asr():
    asr = PromptEchoASR()
    yield asr
    asr.stop()


def reversed_pcm(data: bytes) -> bytes:
    samples = array.array("h", data)
    samples.reverse()
    return samples.tobytes()


async def test_asr_echo_of_its_hotword_prompt_is_not_a_turn(start_gateway, prompt_echo_asr, fake_llm):
    """asr-hotword-echo (PLAN §6.2)

    On noise or near-silence Qwen3-ASR returns its hotword prompt instead of a
    transcript.  Here a burst with no words in it (time-reversed speech, so
    that the VAD opens a segment) meets an ASR that returns the session's
    hotword prompt verbatim: the segment ends in failed 'empty speech' for the
    started item, with no completed, no response and no LLM request.  (Which
    partial echoes also count is not frozen, nor anything about a user who
    really says the hotwords.)  Needs a target that sends ASR, with its prompt,
    to ECHOBRIDGE_ASR_URL, or one that reports the test-only
    ECHOBRIDGE_FAULT_INJECT=asr_echo (the C++ server, which then turns every
    result into the same prompt echo); skipped otherwise.
    """
    gw = start_gateway({"ECHOBRIDGE_ASR_URL": prompt_echo_asr.url, "ECHOBRIDGE_FAULT_INJECT": "asr_echo"})
    client = await Ws.connect(gw)
    try:
        await create_session(client, {"hotwords": ["溟月", "小鲸鱼", "大肥鱼", "星星"]})
        n = client.index()
        before = prompt_echo_asr.prompted
        await client.say(reversed_pcm(pcm(QUESTION)), 1500)
        try:
            terminal = await client.wait_for(ASR_TERMINAL, after=n, timeout=ASR_TIMEOUT_S)
        except TimeoutError:
            terminal = None
        if prompt_echo_asr.prompted == before and gw.fault_inject() != "asr_echo":
            pytest.skip("no ASR request with a prompt reached ECHOBRIDGE_ASR_URL, and no ECHOBRIDGE_FAULT_INJECT=asr_echo")
        assert terminal is not None and terminal.type == FAILED, terminal and terminal.data
        started = await client.wait_for(STARTED, after=n, timeout=1)
        assert terminal.data["item_id"] == started.data["item_id"]
        assert terminal.data["error"] == "empty speech"
        await client.quiet(1.5)
        assert set(asr_types(client, n)) == {STARTED, FAILED}, asr_types(client, n)
        assert not [e.type for e in client.events[n:] if e.type.startswith("response.") or e.type == "error"]
        assert fake_llm.chat_requests() == []
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# max speech duration (needs a restart with an override)
# ---------------------------------------------------------------------------

MAX_SPEECH_OVERRIDES = {"ECHOBRIDGE_VAD_MAX_SPEECH_MS": "2000"}


async def test_max_speech_duration_forces_an_endpoint(start_gateway, fake_llm):
    """vad-max-speech

    With ECHOBRIDGE_VAD_MAX_SPEECH_MS=2000, continuous speech is endpointed
    and transcribed after ~2 s of speech even though the user has not paused:
    the first completed arrives while the client is still talking and holds
    only the beginning of the request.
    """
    gw = start_gateway(MAX_SPEECH_OVERRIDES)
    client = await Ws.connect(gw)
    try:
        await create_session(client)
        fake_llm.reset(Reply(text="嗯。"))
        n = client.index()
        speak = asyncio.create_task(client.say(pcm(STORY)))
        completed = await client.wait_for(COMPLETED, after=n, timeout=ASR_TIMEOUT_S)
        assert not speak.done(), "first completed only after the whole request was sent"
        t_last = await speak
        assert completed.t < t_last
        started = await client.wait_for(STARTED, after=n, timeout=1)
        assert started.data["item_id"] == completed.data["item_id"]
        head = norm(completed.data["transcript"])
        assert 2 <= len(head) < len(STORY_TEXT) * 0.7, completed.data["transcript"]
        assert similar(head, STORY_TEXT[: len(head)]) >= 0.6, completed.data["transcript"]
        await client.wait_done(after=n, timeout=TURN_TIMEOUT_S)
        # Picked by text: the gateway may also have speculated on a shorter head.
        chats = fake_llm.chat_requests()
        assert any(r.last_user_text() == completed.data["transcript"] for r in chats), [
            r.last_user_text() for r in chats
        ]
    finally:
        await client.close()
