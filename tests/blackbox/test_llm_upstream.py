"""Black-box contract: the gateway as a client of the OpenAI-compatible LLM.

Everything is observed at the fake LLM (what the gateway sends upstream and how
it reacts to what the fake streams back) and on the client WebSocket.  The
reference configuration is the deployment one: Silero VAD, real ASR/TTS,
speculative LLM on, prewarm on.

Deliberately NOT frozen here (tuning or Python accidents):

* the exact retry backoff delays (1 s / 2 s, 0 s / 2 s) -- only "retried",
  "bounded" and "fails in time";
* the User-Agent string (only that one is sent);
* optional OpenAI body fields beyond the frozen ones (``stream_options``,
  ``user``, ``reasoning_effort`` ...): only model, stream, max_tokens,
  temperature, thinking, the messages and tools/tool_choice are frozen;
* tolerance of malformed JSON lines inside the SSE stream;
* how the upstream connection is kept warm: a ``GET <base>/models`` (the
  Python gateway, at session.create and at speech start), a bare TCP/TLS
  connect, or a keep-alive pool shared across sessions all pass.  Only the
  effect is frozen: each turn's chat request goes out on a connection that was
  open at least ``WARM_LEAD_S`` before it.  Warm-ups may be rate-limited (the
  Python gateway: at most one per 5 s), so those tests leave a conversational
  pause (``TURN_GAP_S``) before a turn;
* reusing the very same upstream connection from one turn to the next (the
  Python gateway drops it after every streamed answer);
* what happens to idle upstream connections when a session ends, and which
  connection the next session uses (one client per session in the Python
  gateway); only "the streams in flight are closed, nothing follows" is frozen;
* the speculative path's error masking (``spec-error-masking``).  Tests that
  count upstream requests on error paths therefore run with
  ``ECHOBRIDGE_LLM_SPECULATIVE=0`` so that one user turn is one request.

Upstream connection state comes from the fake LLM: ``connections()`` (when
each connection was opened), ``conn_closed`` / ``wait_conn_closed`` (closed by
the gateway or still open); raw SSE bodies are served with
``Reply(raw_sse=...)``.  None of them looks at the gateway.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Callable

import pytest
import pytest_asyncio

from .harness import (
    FakeLLM,
    RecordedRequest,
    Reply,
    UpstreamConn,
    Ws,
    free_port,
    load_pcm16k,
)

ASR_DONE = "conversation.item.input_audio_transcription.completed"
TEXT_DELTA = "response.output_text.delta"
TEXT_DONE = "response.output_text.done"
FC_DONE = "response.function_call_arguments.done"

QUESTION = "blackbox-audio/question.wav"  # "你好呀，今天过得怎么样？"

# Deployment defaults the default gateway runs with (env file + harness).
DEFAULT_KEY = "bb-llm-key"
DEFAULT_MAX_TOKENS = 400
DEFAULT_TEMPERATURE = 0.6

# Error-path configuration: one request per turn, short upstream timeouts.
FIRST_TOKEN_S = 1.5
TOTAL_S = 4.0
FAULTS = {
    "ECHOBRIDGE_LLM_SPECULATIVE": "0",
    "ECHOBRIDGE_LLM_PREWARM": "0",
    "ECHOBRIDGE_LLM_FIRST_TOKEN_TIMEOUT_S": str(FIRST_TOKEN_S),
    "ECHOBRIDGE_LLM_TOTAL_TIMEOUT_S": str(TOTAL_S),
}

# Nothing listens here: connection refused for every attempt.
DEAD_PORT = free_port()

# A chat request "rides a warm connection" when that connection was open at
# least this long before the POST.  On the loopback fake a cold connect shows
# up as about 1 ms; the Python gateway's warm connections are 2 s or more old.
WARM_LEAD_S = 0.1
# The pause before a turn whose chat request must ride a warm connection.  An
# engine may rate-limit its warm-ups (the Python gateway warms at most once per
# 5 s, so a turn that starts sooner after the last warm-up goes out cold); a
# few seconds between turns is an ordinary conversational pause.
TURN_GAP_S = 6.0

_PCM: dict[str, bytes] = {}


def pcm(name: str) -> bytes:
    if name not in _PCM:
        _PCM[name] = load_pcm16k(name)
    return _PCM[name]


# ---------------------------------------------------------------------------
# Raw SSE bodies
# ---------------------------------------------------------------------------


def sse(delta: dict[str, Any] | None = None, finish: str | None = None) -> str:
    """One OpenAI ``chat.completion.chunk`` SSE event."""
    chunk = {
        "id": "chatcmpl-raw",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": "bb-model",
        "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
    }
    return "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"


def sse_obj(obj: dict[str, Any]) -> str:
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


SSE_DONE = "data: [DONE]\n\n"


def serve_raw(
    fake_llm: FakeLLM,
    blocks: list[str],
    match: Callable[[RecordedRequest], bool] = lambda _req: True,
    delay: float = 0.03,
) -> None:
    """Answer every matching chat request with ``blocks`` verbatim (others get
    the default reply)."""
    raw = Reply(raw_sse=list(blocks), chunk_delay_s=delay)
    fake_llm.respond(lambda req: raw if match(req) else Reply())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def conn_of(fake_llm: FakeLLM, req: RecordedRequest) -> UpstreamConn:
    for conn in fake_llm.connections():
        if conn.conn_id == req.conn_id:
            return conn
    raise AssertionError(f"fake LLM has no connection {req.conn_id}")


def assert_rides_warm_connection(fake_llm: FakeLLM, chat: RecordedRequest, label: str) -> None:
    """The connection that carried ``chat`` was open ``WARM_LEAD_S`` or more
    before it: the request did not wait for a fresh TCP (+TLS) connect."""
    lead = chat.t - conn_of(fake_llm, chat).opened_at
    assert lead >= WARM_LEAD_S, (
        f"{label}: the chat request went out {lead * 1000:.0f} ms after its upstream "
        f"connection was opened (a cold connect; expected >= {WARM_LEAD_S * 1000:.0f} ms)"
    )


def in_flight_chats(fake_llm: FakeLLM) -> list[RecordedRequest]:
    """Chat requests the fake is still answering."""
    return [r for r in fake_llm.chat_requests() if not r.completed and r.ended_at is None]


async def drop_upstream_connections(fake_llm: FakeLLM) -> set[int]:
    """The upstream closes every open connection (as a provider's keep-alive
    timeout does); returns their ids once all are closed."""
    ids = {c.conn_id for c in fake_llm.connections() if not fake_llm.conn_closed(c.conn_id)}
    fake_llm.disconnect_all()
    for conn_id in sorted(ids):
        assert await fake_llm.wait_conn_closed(conn_id, 3.0), f"fake LLM did not drop connection {conn_id}"
    return ids


async def speak_turn(ws: Ws, audio: str = QUESTION):
    """Say one utterance; return (event index before it, transcription event)."""
    n = ws.index()
    await ws.say(pcm(audio))
    asr = await ws.wait_for(ASR_DONE, after=n, timeout=30)
    assert asr.data.get("transcript"), "ASR produced no transcript"
    return n, asr


def text_deltas(ws: Ws, after: int, response_id: str | None = None) -> str:
    return "".join(
        e.data.get("delta", "")
        for e in ws.events[after:]
        if e.type == TEXT_DELTA and (response_id is None or e.data.get("response_id") == response_id)
    )


def raw_text_after(ws: Ws, after: int) -> str:
    return "\n".join(json.dumps(e.data, ensure_ascii=False) for e in ws.events[after:])


def assert_llm_error(done) -> None:
    assert done.type == "response.done", done.data
    assert done.data.get("status") == "failed", done.data
    assert done.data.get("reason") == "llm_error", done.data


async def open_session(gw) -> Ws:
    client = await Ws.connect(gw)
    await client.session_create()
    return client


# ===========================================================================
# Default (deployment) configuration
# ===========================================================================


async def test_chat_request_is_authenticated_json_post_to_llm_url(session, fake_llm):
    """llm-endpoint-headers: POST to ECHOBRIDGE_LLM_URL verbatim, Bearer key, JSON body."""
    n, _ = await speak_turn(session)
    await session.wait_done(after=n, timeout=60)
    req = fake_llm.chat_requests()[-1]
    assert req.method == "POST"
    assert req.path == "/v1/chat/completions"
    assert req.headers.get("authorization") == f"Bearer {DEFAULT_KEY}"
    assert req.headers.get("content-type", "").split(";")[0].strip().lower() == "application/json"
    # Some provider front ends reject requests without a User-Agent; the exact
    # string is not part of the contract.
    assert req.headers.get("user-agent")
    assert isinstance(req.body, dict), "the body must be one JSON object"


async def test_chat_request_body_defaults(session, fake_llm):
    """llm-body: model from ECHOBRIDGE_LLM_MODEL, stream, max_tokens, temperature,
    thinking disabled; no tools/tool_choice when the session declares no tools;
    the first message is the system prompt, the last one the transcript.

    Other optional OpenAI fields (``stream_options`` for usage metering,
    ``user`` ...) are allowed."""
    n, asr = await speak_turn(session)
    await session.wait_done(after=n, timeout=60)
    req = fake_llm.chat_requests()[-1]
    body = req.body
    assert body["model"] == fake_llm.model  # never session.create's "model"
    assert body["stream"] is True
    assert body["max_tokens"] == DEFAULT_MAX_TOKENS
    assert body["temperature"] == pytest.approx(DEFAULT_TEMPERATURE)
    assert body["thinking"] == {"type": "disabled"}
    for absent in ("tools", "tool_choice"):
        assert absent not in body, f"{absent!r} sent although the session declares no tools: {sorted(body)}"
    messages = body["messages"]
    assert messages[0]["role"] == "system"
    assert messages[-1] == {"role": "user", "content": asr.data["transcript"]}


async def test_first_turn_chat_rides_a_connection_opened_in_advance(ws, fake_llm):
    """llm-prewarm (effect): the first turn of a fresh session sends its chat
    request on an upstream connection that was already open (``WARM_LEAD_S``
    before it), so the answer never waits for a TCP/TLS connect.  Warming up is
    not a chat request: none goes upstream before the user speaks.

    Not frozen: how the connection is warmed (the Python gateway sends
    GET <base>/models at session.create) or whether it is shared with other
    sessions.
    """
    await ws.session_create()
    await ws.quiet(1.0)
    assert not fake_llm.chat_requests(), "a chat request went upstream before the user spoke"
    n, _ = await speak_turn(ws)
    await ws.wait_done(after=n, timeout=60)
    chats = fake_llm.chat_requests()
    assert chats
    assert_rides_warm_connection(fake_llm, chats[0], "first turn")


@pytest.mark.slow
async def test_chat_after_upstream_drop_rides_a_rewarmed_connection(session, fake_llm):
    """vad-start-llm-prewarm (effect): while the session idled, the upstream closed
    every connection (a provider's keep-alive timeout).  The next turn's chat
    request still goes out on a connection that was open ``WARM_LEAD_S`` before
    it: the gateway opens a new one before it needs it (while the user talks),
    not after the transcript is final.

    Not frozen: how or exactly when the connection is re-opened (the Python
    gateway sends GET <base>/models at speech start, at most once per 5 s).
    """
    await session.quiet(1.0)  # a session-start warm-up, if any, has finished
    dropped = await drop_upstream_connections(fake_llm)
    await session.quiet(TURN_GAP_S)
    before = len(fake_llm.chat_requests())
    n, _ = await speak_turn(session)
    await session.wait_done(after=n, timeout=60)
    chat = fake_llm.chat_requests()[before]
    assert chat.conn_id not in dropped
    assert_rides_warm_connection(fake_llm, chat, "turn after the upstream dropped its connections")


@pytest.mark.slow
async def test_chat_requests_ride_an_already_open_connection(session, fake_llm):
    """llm-keepalive-reuse (effect): in a conversation (turns ``TURN_GAP_S`` apart)
    the chat request of every turn goes out on an upstream connection that was
    already open ``WARM_LEAD_S`` before it, so no turn waits for a fresh connect.

    Not frozen: that the connection carried an earlier request, or reusing the
    very same connection across turns.  The Python gateway stops reading at
    ``data: [DONE]`` before the chunked terminator, so its HTTP client drops
    that connection and warms a new one when the user speaks again.
    """
    for turn in range(2):
        if turn:
            await session.quiet(TURN_GAP_S)
        before = len(fake_llm.chat_requests())
        n, _ = await speak_turn(session)
        await session.wait_done(after=n, timeout=60)
        assert_rides_warm_connection(fake_llm, fake_llm.chat_requests()[before], f"turn {turn + 1}")


async def test_session_close_closes_in_flight_upstream_stream(session, fake_llm):
    """session-close-aborts-upstream: session.close while the answer streams closes
    the connection of every chat request still in flight, and no chat request
    follows.

    Not frozen (was llm-per-session-conn): what happens to idle keep-alive
    connections when the session ends, or which connection the next session
    uses -- an engine may share one pool across sessions.
    """
    fake_llm.default_reply = Reply(text="这是一个很长很长的回答，" * 8, chunk_delay_s=0.3)
    n, _ = await speak_turn(session)
    await session.wait_for(TEXT_DELTA, after=n, timeout=30)
    in_flight = in_flight_chats(fake_llm)
    assert in_flight, "precondition: the answer is still streaming upstream"
    count = len(fake_llm.chat_requests())
    m = session.index()
    await session.send({"type": "session.close"})
    await session.wait_for("session.closed", after=m, timeout=5)
    for req in in_flight:
        assert await fake_llm.wait_conn_closed(req.conn_id, 3.0), "upstream stream still open after session.close"
    await asyncio.sleep(3.0)
    assert len(fake_llm.chat_requests()) == count, "a chat request followed session.close"


async def test_only_delta_content_is_forwarded_from_sse(session, fake_llm):
    """llm-sse-content: SSE comments, event: lines, usage chunks with empty choices and
    reasoning_content are ignored; delta.content is forwarded; [DONE] ends the turn."""
    reasoning = ["用户在问候我", "，我应该礼貌回答"]
    serve_raw(
        fake_llm,
        [
            ": keep-alive\n\n",
            sse({"role": "assistant", "content": None, "reasoning_content": ""}),
            sse({"content": None, "reasoning_content": reasoning[0]}),
            ": still thinking\n\n",
            sse({"content": None, "reasoning_content": reasoning[1]}),
            sse({"content": "今天"}),
            sse({"content": "过得"}),
            "event: message\n" + sse({"content": "很好"}),
            sse({"content": "，谢谢"}),
            sse({"content": "你。"}),
            sse({}, finish="stop"),
            sse_obj(
                {
                    "id": "chatcmpl-raw",
                    "object": "chat.completion.chunk",
                    "choices": [],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 9, "total_tokens": 29},
                }
            ),
            SSE_DONE,
        ]
    )
    n, _ = await speak_turn(session)
    done = await session.wait_done(after=n, timeout=60)
    assert done.type == "response.done" and done.data.get("status") == "completed", done.data
    rid = done.data["response_id"]
    assert text_deltas(session, n, rid) == "今天过得很好，谢谢你。"
    text_done = [e for e in session.events[n:] if e.type == TEXT_DONE and e.data.get("response_id") == rid]
    assert text_done and text_done[-1].data.get("text") == "今天过得很好，谢谢你。"
    seen = raw_text_after(session, n)
    for part in reasoning:
        assert part.strip("，") not in seen, "reasoning_content leaked to the client"


async def test_stream_without_done_marker_completes(session, fake_llm):
    """llm-sse-content: a stream that ends cleanly without data: [DONE] is a normal end."""
    serve_raw(
        fake_llm,
        [
            sse({"role": "assistant", "content": ""}),
            sse({"content": "没有结束"}),
            sse({"content": "标记也行。"}),
            sse({}, finish="stop"),
        ]
    )
    n, _ = await speak_turn(session)
    done = await session.wait_done(after=n, timeout=60)
    assert done.type == "response.done" and done.data.get("status") == "completed", done.data
    assert text_deltas(session, n, done.data["response_id"]) == "没有结束标记也行。"


SET_EMOTION = {
    "type": "function",
    "name": "set_emotion",
    "description": "改变表情",
    "parameters": {
        "type": "object",
        "properties": {"emotion": {"type": "string", "enum": ["happy", "sad"]}},
        "required": ["emotion"],
    },
}
GET_WEATHER = {
    "type": "function",
    "name": "get_weather",
    "description": "查询天气",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}


def _tool_frag(index: int, *, call_id: str = "", name: str = "", arguments: str = "") -> str:
    call: dict[str, Any] = {"index": index}
    if call_id:
        call["id"] = call_id
        call["type"] = "function"
    function: dict[str, Any] = {"arguments": arguments}
    if name:
        function["name"] = name
    call["function"] = function
    return sse({"tool_calls": [call]})


async def test_interleaved_tool_call_fragments_are_joined_per_index(ws, fake_llm):
    """llm-sse-tool-accumulation (+ llm-body tools/tool_choice): tool-call fragments are
    accumulated per index (id/name from the first fragment, arguments concatenated)
    and relayed in index order."""
    await ws.session_create(tools=[SET_EMOTION, GET_WEATHER])
    serve_raw(
        fake_llm,
        [
            sse({"role": "assistant", "content": None}),
            _tool_frag(0, call_id="call_bb_emotion", name="set_emotion"),
            _tool_frag(1, call_id="call_bb_weather", name="get_weather"),
            _tool_frag(0, arguments='{"emo'),
            _tool_frag(1, arguments='{"city":'),
            _tool_frag(0, arguments='tion": "happy"}'),
            _tool_frag(1, arguments=' "北京"}'),
            sse({}, finish="tool_calls"),
            SSE_DONE,
        ],
        match=lambda req: bool(req.messages) and req.messages[-1].get("role") == "user",
    )
    n, _ = await speak_turn(ws)
    fc = await ws.wait_for(FC_DONE, after=n, timeout=60)
    items = fc.data["items"]
    assert [(i["call_id"], i["name"]) for i in items] == [
        ("call_bb_emotion", "set_emotion"),
        ("call_bb_weather", "get_weather"),
    ]
    assert json.loads(items[0]["arguments"]) == {"emotion": "happy"}
    assert json.loads(items[1]["arguments"]) == {"city": "北京"}

    first = fake_llm.chat_requests()[0].body
    assert first["tool_choice"] == "auto"
    assert sorted(t["function"]["name"] for t in first["tools"]) == ["get_weather", "set_emotion"]

    await ws.send(
        {
            "type": "conversation.item.create",
            "items": [
                {"type": "message", "role": "tool", "call_id": "call_bb_emotion",
                 "content": [{"type": "input_text", "text": "ok"}]},
                {"type": "message", "role": "tool", "call_id": "call_bb_weather",
                 "content": [{"type": "input_text", "text": "晴"}]},
            ],
        }
    )
    done = await ws.wait_for(
        "response.done", after=n, timeout=60, where=lambda d: d.get("status") == "completed"
    )
    assert done.data.get("status") == "completed"


async def test_cancel_closes_upstream_stream_and_sends_nothing_more(session, fake_llm):
    """cancel-aborts-upstream-llm: response.cancel while the LLM is streaming closes the
    upstream stream (the connection of every chat request in flight); no further
    chat request follows.  Idle keep-alive connections may stay open."""
    fake_llm.default_reply = Reply(text="这是一个很长很长的回答，" * 8, chunk_delay_s=0.3)
    n, _ = await speak_turn(session)
    first = await session.wait_for(TEXT_DELTA, after=n, timeout=30)
    rid = first.data["response_id"]
    in_flight = in_flight_chats(fake_llm)
    assert in_flight, "precondition: the answer is still streaming upstream"
    await session.send({"type": "response.cancel", "response_id": rid})
    await session.wait_for(
        "response.canceled", after=n, timeout=5, where=lambda d: d.get("response_id") == rid
    )
    chats = fake_llm.chat_requests()
    for req in in_flight:
        assert await fake_llm.wait_conn_closed(req.conn_id, 3.0), "upstream stream still open after cancel"
    await session.quiet(3.0)
    assert len(fake_llm.chat_requests()) == len(chats), "a chat request followed the cancel"


async def test_client_disconnect_closes_upstream_stream(ws, fake_llm):
    """session-disconnect-aborts-upstream: dropping the WebSocket mid-answer (no
    session.close) closes the upstream stream (the connection of every chat
    request in flight); no retry or new request follows.  Idle keep-alive
    connections may stay open."""
    await ws.session_create()
    fake_llm.default_reply = Reply(text="这是一个很长很长的回答，" * 8, chunk_delay_s=0.3)
    n, _ = await speak_turn(ws)
    await ws.wait_for(TEXT_DELTA, after=n, timeout=30)
    in_flight = in_flight_chats(fake_llm)
    assert in_flight, "precondition: the answer is still streaming upstream"
    await ws.close()
    chats = fake_llm.chat_requests()
    for req in in_flight:
        assert await fake_llm.wait_conn_closed(req.conn_id, 3.0), "upstream stream still open after disconnect"
    await asyncio.sleep(3.0)
    assert len(fake_llm.chat_requests()) == len(chats), "a chat request followed the disconnect"


# ===========================================================================
# LLM settings from the environment
# ===========================================================================


def _custom_overrides(fake_llm: FakeLLM) -> dict[str, str]:
    return {
        "ECHOBRIDGE_LLM_URL": f"http://{fake_llm.host}:{fake_llm.port}/bbproxy/v1/chat/completions",
        "ECHOBRIDGE_LLM_MODEL": "bb-custom-model",
        "ECHOBRIDGE_LLM_API_KEY": "bb-custom-key",
        "ECHOBRIDGE_LLM_MAX_TOKENS": "123",
        "ECHOBRIDGE_LLM_TEMPERATURE": "0.25",
        "ECHOBRIDGE_LLM_THINKING": "enabled",
    }


@pytest_asyncio.fixture
async def custom_ws(start_gateway, fake_llm):
    gw = start_gateway(_custom_overrides(fake_llm))
    client = await Ws.connect(gw)
    yield client
    await client.close()


async def test_llm_settings_shape_upstream_requests(custom_ws, fake_llm):
    """llm-endpoint-headers / llm-body: URL (verbatim), API key, model, max_tokens and
    temperature come from the environment; every upstream request that carries
    a key carries this one.

    A warm-up request is not required (``llm-prewarm`` is frozen by its
    effect); if the target warms up with GET <base>/models, as the Python
    gateway does, the base is derived from ECHOBRIDGE_LLM_URL."""
    await custom_ws.session_create()
    n, _ = await speak_turn(custom_ws)
    await custom_ws.wait_done(after=n, timeout=60)
    req = fake_llm.chat_requests()[-1]
    assert req.method == "POST"
    assert req.path == "/bbproxy/v1/chat/completions"
    assert req.headers.get("authorization") == "Bearer bb-custom-key"
    assert req.body["model"] == "bb-custom-model"
    assert req.body["max_tokens"] == 123
    assert req.body["temperature"] == pytest.approx(0.25)

    keys = {r.headers["authorization"] for r in fake_llm.requests if "authorization" in r.headers}
    assert keys == {"Bearer bb-custom-key"}, keys
    for get in fake_llm.models_requests():
        assert get.path == "/bbproxy/v1/models", get.path


async def test_thinking_enabled_requests_reasoning_but_never_speaks_it(custom_ws, fake_llm):
    """llm-thinking-enabled (+ llm-sse-content): THINKING=enabled sends
    thinking {type: enabled}; the streamed reasoning_content never reaches the
    client.  Not frozen: ``reasoning_effort`` (hard-coded "low" in the Python
    gateway, not an env setting)."""
    await custom_ws.session_create()
    fake_llm.default_reply = Reply(reasoning="让我仔细想一想这个问题", text="我想好了。")
    n, _ = await speak_turn(custom_ws)
    done = await custom_ws.wait_done(after=n, timeout=60)
    body = fake_llm.chat_requests()[-1].body
    assert body["thinking"] == {"type": "enabled"}
    assert done.type == "response.done" and done.data.get("status") == "completed", done.data
    assert text_deltas(custom_ws, n, done.data["response_id"]) == "我想好了。"
    assert "仔细想" not in raw_text_after(custom_ws, n)


# ===========================================================================
# Upstream failures (speculative LLM off: one request per turn)
# ===========================================================================


@pytest_asyncio.fixture
async def faults_ws(start_gateway):
    gw = start_gateway(FAULTS)
    client = await open_session(gw)
    yield client
    await client.close()


# Replies on this gateway avoid clause punctuation so that TTS runs only after
# the LLM stream has ended (the short total timeout must not race TTS).


async def test_prewarm_disabled_sends_no_models_request(faults_ws, fake_llm):
    """llm-prewarm / vad-start-llm-prewarm: ECHOBRIDGE_LLM_PREWARM=0 sends no warm-up
    request (no GET <base>/models, nor anything else), neither on session.create
    nor on speech start: the turn's chat request is the only upstream request."""
    fake_llm.default_reply = Reply(text="好的")
    n, _ = await speak_turn(faults_ws)
    done = await faults_ws.wait_done(after=n, timeout=60)
    assert done.data.get("status") == "completed", done.data
    assert fake_llm.chat_requests()
    assert [(r.method, r.path) for r in fake_llm.requests if not r.is_chat] == []


async def test_empty_completion_reports_empty_without_retry(faults_ws, fake_llm):
    """llm-sse-empty: a 200 stream with neither content nor tool calls ends the turn with
    response.done{status: empty}; it is not retried."""
    fake_llm.default_reply = Reply(text="")
    n, _ = await speak_turn(faults_ws)
    done = await faults_ws.wait_done(after=n, timeout=60)
    assert done.type == "response.done" and done.data.get("status") == "empty", done.data
    assert text_deltas(faults_ws, n) == ""
    await faults_ws.quiet(2.5)
    assert len(fake_llm.chat_requests()) == 1


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
async def test_transient_upstream_status_is_retried(faults_ws, fake_llm, status):
    """llm-retry-http: 429/500/502/503/504 is retried with the identical request; the
    client only sees the successful answer."""
    fake_llm.script(Reply(status=status), Reply(text="重试成功了"))
    n, _ = await speak_turn(faults_ws)
    done = await faults_ws.wait_done(after=n, timeout=60)
    assert done.type == "response.done" and done.data.get("status") == "completed", done.data
    assert text_deltas(faults_ws, n) == "重试成功了"
    chats = fake_llm.chat_requests()
    assert len(chats) == 2
    assert chats[1].body == chats[0].body


async def test_persistent_server_error_fails_turn_after_bounded_retries(faults_ws, fake_llm):
    """llm-retry-http: a persistent 503 is retried a bounded number of times (at most 3
    requests), then the turn fails with llm_error and nothing more is sent."""
    fake_llm.default_reply = Reply(status=503)
    n, _ = await speak_turn(faults_ws)
    done = await faults_ws.wait_done(after=n, timeout=60)
    assert_llm_error(done)
    chats = fake_llm.chat_requests()
    assert 2 <= len(chats) <= 3, len(chats)
    assert done.t - chats[0].t < 10.0
    assert text_deltas(faults_ws, n) == ""
    await faults_ws.quiet(3.0)
    assert len(fake_llm.chat_requests()) == len(chats)


@pytest.mark.parametrize("status", [400, 401])
async def test_client_error_status_fails_turn_without_retry(faults_ws, fake_llm, status):
    """llm-retry-http: a non-retryable status (400, 401) fails the turn with llm_error at
    once, with a single request."""
    fake_llm.default_reply = Reply(status=status, error_body='{"error":{"message":"no","type":"invalid_request_error"}}')
    n, _ = await speak_turn(faults_ws)
    done = await faults_ws.wait_done(after=n, timeout=60)
    assert_llm_error(done)
    first = fake_llm.chat_requests()[0]
    assert done.t - first.t < 3.0
    await faults_ws.quiet(2.5)
    assert len(fake_llm.chat_requests()) == 1


async def test_stall_before_first_token_is_retried(faults_ws, fake_llm):
    """llm-retry-stall: a 200 stream that sends nothing within FIRST_TOKEN_TIMEOUT_S is
    abandoned (connection closed) and retried; the client gets only the retry's text."""
    fake_llm.script(Reply(text="这句不该出现", stall_after_headers_s=20), Reply(text="第二次回答"))
    n, _ = await speak_turn(faults_ws)
    done = await faults_ws.wait_done(after=n, timeout=60)
    assert done.type == "response.done" and done.data.get("status") == "completed", done.data
    assert text_deltas(faults_ws, n) == "第二次回答"
    chats = fake_llm.chat_requests()
    assert len(chats) == 2
    assert chats[1].t - chats[0].t < FIRST_TOKEN_S + 2.5
    assert chats[1].body == chats[0].body
    assert await fake_llm.wait_conn_closed(chats[0].conn_id, 2.0), "stalled stream was not abandoned"


async def test_persistent_stall_fails_turn(faults_ws, fake_llm):
    """llm-retry-stall: a stream that keeps stalling fails the turn with llm_error after
    a bounded number of attempts (at most 3)."""
    fake_llm.default_reply = Reply(text="这句不该出现", stall_after_headers_s=30)
    n, _ = await speak_turn(faults_ws)
    done = await faults_ws.wait_done(after=n, timeout=60)
    assert_llm_error(done)
    chats = fake_llm.chat_requests()
    assert 2 <= len(chats) <= 3, len(chats)
    assert done.t - chats[0].t < 3 * FIRST_TOKEN_S + 6.0
    assert text_deltas(faults_ws, n) == ""


async def test_in_stream_error_fails_turn_without_retry(faults_ws, fake_llm):
    """llm-sse-error: an error object inside the stream fails the turn with llm_error;
    text already sent stays, and the request is not retried."""
    serve_raw(
        fake_llm,
        [
            sse({"role": "assistant", "content": ""}),
            sse({"content": "我先说"}),
            sse_obj({"error": {"message": "upstream exploded", "type": "server_error"}}),
        ]
    )
    n, _ = await speak_turn(faults_ws)
    done = await faults_ws.wait_done(after=n, timeout=60)
    assert_llm_error(done)
    assert text_deltas(faults_ws, n) == "我先说"
    await faults_ws.quiet(2.5)
    assert len(fake_llm.chat_requests()) == 1


async def test_failure_after_content_is_not_replayed(faults_ws, fake_llm):
    """llm-no-replay-after-content: the upstream dies after content reached the client:
    llm_error, the partial text stays, and the request is not repeated."""
    fake_llm.default_reply = Reply(text="前半句已经说出去了后半句", close_mid_stream=True)
    n, _ = await speak_turn(faults_ws)
    done = await faults_ws.wait_done(after=n, timeout=60)
    assert_llm_error(done)
    assert text_deltas(faults_ws, n) == "前半句已"
    await faults_ws.quiet(2.5)
    assert len(fake_llm.chat_requests()) == 1


async def test_total_timeout_after_content_is_not_replayed(faults_ws, fake_llm):
    """llm-no-replay-after-content: a stream still dripping at ECHOBRIDGE_LLM_TOTAL_TIMEOUT_S
    fails with llm_error in time; what was sent stays; no retry."""
    full = "一二三四五六七八九十一二三四"
    fake_llm.default_reply = Reply(text=full, chunk_delay_s=1.0)  # ~7 s of stream
    n, _ = await speak_turn(faults_ws)
    done = await faults_ws.wait_done(after=n, timeout=60)
    assert_llm_error(done)
    chat = fake_llm.chat_requests()[0]
    assert done.t - chat.t < TOTAL_S + 3.0
    sent = text_deltas(faults_ws, n)
    assert sent and full.startswith(sent) and sent != full
    await faults_ws.quiet(2.5)
    assert len(fake_llm.chat_requests()) == 1


async def test_upstream_without_response_headers_fails_turn_in_time(faults_ws, fake_llm):
    """llm-network-errors: an upstream that never sends response headers does not hang
    the turn: llm_error within (3 attempts x TOTAL_TIMEOUT_S) plus slack."""
    fake_llm.default_reply = Reply(text="太迟了", first_delay_s=20)  # far beyond TOTAL_S
    n, _ = await speak_turn(faults_ws)
    done = await faults_ws.wait_done(after=n, timeout=90)
    assert_llm_error(done)
    chats = fake_llm.chat_requests()
    assert 1 <= len(chats) <= 3, len(chats)
    assert done.t - chats[0].t < 3 * TOTAL_S + 8.0
    assert text_deltas(faults_ws, n) == ""


async def test_cancel_during_retry_backoff_prevents_retry(faults_ws, fake_llm):
    """cancel-suppresses-llm-retry: response.cancel while a failed request waits for its
    retry gives response.canceled, and no further request is sent."""
    fake_llm.default_reply = Reply(status=503)
    n, _ = await speak_turn(faults_ws)
    await asyncio.to_thread(fake_llm.wait_chat, 1, 30)
    await faults_ws.send({"type": "response.cancel"})
    await faults_ws.wait_for("response.canceled", after=n, timeout=5)
    count = len(fake_llm.chat_requests())
    await faults_ws.quiet(4.0)
    assert len(fake_llm.chat_requests()) == count, "the canceled turn retried upstream"
    assert not [e for e in faults_ws.events[n:] if e.type == "response.done"]


# ===========================================================================
# Unreachable upstream
# ===========================================================================


async def test_unreachable_llm_fails_turn(start_gateway):
    """llm-network-errors: connection refused for every attempt: the session still works
    and the turn fails with llm_error in bounded time."""
    gw = start_gateway({"ECHOBRIDGE_LLM_URL": f"http://127.0.0.1:{DEAD_PORT}/v1/chat/completions"})
    client = await open_session(gw)
    try:
        n, asr = await speak_turn(client)
        done = await client.wait_done(after=n, timeout=60)
        assert_llm_error(done)
        assert done.t - asr.t < 15.0
        assert text_deltas(client, n) == ""
    finally:
        await client.close()

