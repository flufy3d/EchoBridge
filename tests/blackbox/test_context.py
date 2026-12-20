"""Black-box contract: what the gateway sends to the LLM as conversation context.

Everything here is observed at the fake OpenAI-compatible LLM (the request
bodies the gateway POSTs) and driven only through the WebSocket protocol.

Frozen contract
---------------
* ``messages[0]`` is the only system message.  Its content is the
  ``session.create`` instructions verbatim (no strip, no truncation), then
  ``"\\n\\n"``, then the gateway's voice/output rules (docs/PLAN.md §8.2).
  Blank, missing, null or non-string instructions are replaced by a neutral
  one-line persona, followed by the same ``"\\n\\n"`` + rules.
* After the system message comes the plain conversation and nothing else: no
  time, date, memory, summary or device block.  User entries carry the ASR
  transcript exactly as ``...input_audio_transcription.completed`` reported it;
  assistant entries carry the streamed reply exactly as
  ``response.output_text.done`` reported it.
* Tool hops are recorded as OpenAI ``assistant.tool_calls`` + ``tool`` messages.
* The history window keeps roughly the last 60 messages (no token budget, no
  summarization) and never starts with an orphan ``tool`` message.
* Interrupted replies are dropped from history; failed and empty replies keep
  the user message.  Greetings, stop phrases and client text items never reach
  the LLM (a speculative request the gateway aborts before it completes is
  tolerated) and never enter history.
* Persona, history and tools belong to one WebSocket session.

The wording of the rules and of the neutral persona is product tuning, not
protocol, so it is not frozen here.  What is frozen is the layout above and
that there is exactly one rules text: non-empty and identical on every request
of every session, whatever the persona (and one neutral persona for every
blank-instructions variant).  The first rules text and neutral persona seen in
a pytest process are the reference for the rest of that process.
"""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any, Callable

import pytest

from .harness import (
    Event,
    FakeLLM,
    Gateway,
    RecordedRequest,
    Reply,
    ToolCallSpec,
    Ws,
    assert_speech_like,
    default_session,
    load_pcm16k,
)

# ---------------------------------------------------------------------------
# System prompt layout (the wording is learned from the gateway, not frozen)
# ---------------------------------------------------------------------------

# The first rules text / neutral persona seen in this pytest process; every
# later system message must use the same ones.  "persona_rules" marks that the
# rules were seen after real (non-blank) instructions.
_SEEN: dict[str, str] = {}

# Instructions value for a session whose instructions are blank, missing, null
# or not a string: the system message then starts with the neutral persona.
NEUTRAL = None

# "Minimal" neutral persona (docs/PLAN.md §8.2: 中性最小提示词): one short line.
NEUTRAL_MAX_CHARS = 80


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _same_as_seen(seen: dict[str, str], key: str, value: str, what: str) -> None:
    ref = seen.setdefault(key, value)
    assert value == ref, (
        f"{what} differs from the one seen earlier in this run "
        f"(sha256 {_sha256(value)[:12]} vs {_sha256(ref)[:12]}):\n{value!r}\nvs\n{ref!r}"
    )


def split_system(content: Any, instructions: str | None, seen: dict[str, str] | None = None) -> tuple[str, str]:
    """Check the layout of a system content and return ``(persona, rules)``.

    ``instructions`` is what the session sent (``NEUTRAL`` for a blank one).
    The persona must be the instructions verbatim (or a one-line neutral
    persona), then ``"\\n\\n"``, then a non-empty rules text that equals the
    one seen before (``seen``, default: this process).
    """
    seen = _SEEN if seen is None else seen
    assert isinstance(content, str), f"system content is not a string: {content!r}"
    if instructions is not None:
        prefix = instructions + "\n\n"
        assert content.startswith(prefix), (
            "system content is not the instructions verbatim + '\\n\\n' + rules "
            f"(sha256 {_sha256(content)[:12]}): {content[: len(prefix) + 40]!r}"
        )
        persona, rules = instructions, content[len(prefix):]
    else:
        ref = seen.get("rules")
        if ref is not None and content.endswith("\n\n" + ref):
            persona, rules = content[: -len(ref) - 2], ref
        else:
            persona, sep, rules = content.partition("\n\n")
            assert sep, f"neutral system content has no '\\n\\n' before the rules: {content!r}"
        assert persona.strip(), f"neutral persona is blank: {content[:200]!r}"
        assert "\n" not in persona, f"neutral persona is not one line: {persona!r}"
        assert len(persona) <= NEUTRAL_MAX_CHARS, f"neutral persona is not minimal: {persona!r}"
        _same_as_seen(seen, "neutral", persona, "neutral persona")
    assert rules.strip(), f"no voice/output rules after the persona: {content[-200:]!r}"
    _same_as_seen(seen, "rules", rules, "voice/output rules text")
    if instructions is not None and instructions.strip():
        seen["persona_rules"] = "1"
    return persona, rules


def system_msg(instructions: str | None) -> dict[str, Any]:
    """The system message a session with ``instructions`` must send, once
    the rules (and for ``NEUTRAL`` the neutral persona) were seen."""
    assert "rules" in _SEEN, "no system message checked yet"
    persona = instructions if instructions is not None else _SEEN["neutral"]
    return {"role": "system", "content": f"{persona}\n\n{_SEEN['rules']}"}


# ---------------------------------------------------------------------------
# Protocol helpers
# ---------------------------------------------------------------------------

COMPLETED = "conversation.item.input_audio_transcription.completed"
ASR_FAILED = "conversation.item.input_audio_transcription.failed"
TOOL_CALLS = "response.function_call_arguments.done"
DONE = "response.done"
CANCELED = "response.canceled"
TEXT_DELTA = "response.output_text.delta"
TEXT_DONE = "response.output_text.done"

WEATHER_TOOL = {
    "type": "function",
    "name": "get_weather",
    "description": "查询城市天气",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
}
TIME_TOOL = {
    "type": "function",
    "name": "get_time",
    "description": "查询当前时间",
    "parameters": {"type": "object", "properties": {}},
}

_PCM: dict[str, bytes] = {}


def pcm(name: str) -> bytes:
    if name not in _PCM:
        _PCM[name] = load_pcm16k(name)
    return _PCM[name]


HAOBA = "blackbox-audio/not_stop_haoba.wav"  # "好吧。" (shortest non-stop turn)
PHASE5 = "phase5_question_16k.wav"
# Not used: thanks.wav and stop_tingyixia.wav sit near the Silero threshold, so
# depending on frame alignment the VAD keeps <250 ms of speech and reports
# "empty speech" (~30% / ~10% of alignments in an offline probe).
QUESTION = "blackbox-audio/question.wav"
WEATHER = "blackbox-audio/weather.wav"
STOP = "blackbox-audio/stop_tingyixia.wav"  # "停一下。"


def respond(fake_llm: FakeLLM, fn: Callable[[RecordedRequest], Reply]) -> None:
    """Answer every chat request with ``fn(request)``.

    A request-dependent default (instead of a queue) keeps the replies right
    when the gateway issues an extra speculative request for the same turn.
    """
    fake_llm.respond(fn)


def user_count(req: RecordedRequest) -> int:
    return sum(1 for m in req.messages if m.get("role") == "user")


def hop_of(req: RecordedRequest) -> int:
    """Tool hop index: assistant tool_call messages after the last user message."""
    msgs = req.messages
    last = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
    return sum(1 for m in msgs[last + 1 :] if m.get("role") == "assistant" and m.get("tool_calls"))


async def open_session(gateway, *, drop: tuple[str, ...] = (), **fields: Any) -> tuple[Ws, dict[str, Any]]:
    """Connect and send session.create with ``fields`` (``drop`` removes keys)."""
    ws = await Ws.connect(gateway)
    body = default_session()
    body.update(fields)
    for key in drop:
        body.pop(key, None)
    await ws.send(
        {
            "type": "session.create",
            "event_id": "bb_ctx_create",
            "session": body,
            "extension": {
                "asr": {"extra": {}},
                "tts": {"extra": {}},
                "dialog": {"extra": {"enable_loudness_norm": True}},
            },
        }
    )
    created = await ws.wait_for("session.created", timeout=20)
    return ws, created.data


def _position(ws: Ws, event: Event, start: int) -> int:
    for i in range(start, len(ws.events)):
        if ws.events[i] is event:
            return i
    return len(ws.events)


async def run_turn(
    ws: Ws,
    audio: bytes,
    *,
    tool_result: Callable[[str, str], str] | None = None,
    timeout: float = 120,
) -> tuple[str, Event, list[dict[str, Any]]]:
    """Speak one utterance, answer every tool call, return at the turn's end.

    Returns ``(transcript, final event, tool call batches)``; the final event is
    ``response.done`` with a status other than ``tool_calls``, or
    ``response.canceled``.
    """
    n = ws.index()
    await ws.say(audio)
    asr = await ws.wait_for((COMPLETED, ASR_FAILED), after=n, timeout=60)
    assert asr.type == COMPLETED, f"ASR did not produce a transcript: {asr.data}"
    transcript = asr.data["transcript"]
    batches: list[dict[str, Any]] = []
    idx = n
    while True:
        ev = await ws.wait_for((TOOL_CALLS, DONE, CANCELED), after=idx, timeout=timeout)
        idx = _position(ws, ev, idx) + 1
        if ev.type == TOOL_CALLS:
            batches.append(ev.data)
            items = []
            for call in ev.data.get("items", []):
                text = tool_result(call["call_id"], call["name"]) if tool_result else f"结果{call['call_id']}"
                items.append(
                    {
                        "type": "message",
                        "role": "tool",
                        "call_id": call["call_id"],
                        "content": [{"type": "input_text", "text": text}],
                    }
                )
            await ws.send({"type": "conversation.item.create", "items": items})
            continue
        if ev.type == DONE and ev.data.get("status") == "tool_calls":
            continue
        return transcript, ev, batches


def chat_since(fake_llm: FakeLLM, start: int) -> list[RecordedRequest]:
    return fake_llm.chat_requests()[start:]


def history(req: RecordedRequest) -> list[dict[str, Any]]:
    return req.messages[1:]


def assert_single_system(req: RecordedRequest, instructions: str | None) -> tuple[str, str]:
    """``messages[0]`` is the only system message and has the frozen layout
    for ``instructions``; returns ``(persona, rules)``."""
    msgs = req.messages
    assert msgs, "chat request without messages"
    assert msgs[0].get("role") == "system", msgs[0]
    parts = split_system(msgs[0].get("content"), instructions)
    others = [m for m in msgs[1:] if m.get("role") == "system"]
    assert not others, f"extra system messages injected: {others}"
    return parts


def user_msg(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def assistant_msg(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


# ---------------------------------------------------------------------------
# Self-check of the layout helper (it must not accept anything)
# ---------------------------------------------------------------------------


def test_system_layout_check_rejects_wrong_layouts():
    """Not a gateway test: ``split_system`` accepts the frozen layout and
    rejects a changed persona, a missing separator or rules, rules that differ
    between requests, and a multi-line or second neutral persona."""
    seen: dict[str, str] = {}
    assert split_system(" 人格A\n\n规则", " 人格A", seen) == (" 人格A", "规则")
    assert split_system("人格B\n\n\n规则", "人格B\n", seen) == ("人格B\n", "规则")
    assert split_system("中性。\n\n规则", NEUTRAL, seen) == ("中性。", "规则")
    assert split_system("中性。\n\n规则", NEUTRAL, seen) == ("中性。", "规则")
    bad: list[tuple[Any, str | None]] = [
        ("人格A\n\n规则", " 人格A"),  # instructions stripped
        (" 人格A\n规则", " 人格A"),  # one newline only
        (" 人格A\n\n", " 人格A"),  # no rules
        (" 人格A\n\n规则二", " 人格A"),  # different rules
        (" 人格A\n\n规则\n\n人格A", " 人格A"),  # persona-dependent rules
        ("另一个中性。\n\n规则", NEUTRAL),  # a second neutral persona
        ("中\n性。\n\n规则", NEUTRAL),  # multi-line neutral persona
        ("\n\n规则", NEUTRAL),  # blank neutral persona
        ("中性。" * 30 + "\n\n规则", NEUTRAL),  # not minimal
        ("中性。\n\n别的规则", NEUTRAL),  # neutral case with other rules
        (["人格A", "规则"], " 人格A"),  # not a string
    ]
    for content, instructions in bad:
        with pytest.raises(AssertionError):
            split_system(content, instructions, dict(seen))


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

PERSONA = (
    "\n  你是溟月，一只住在深海里的小鲸鱼。\t\n"
    "说话温柔，喜欢用\u201c呀\u201d结尾。🐋 {\"json\": true} <tag> \\n 不是换行\n"
    + "".join(f"第{i}条设定：喜欢收集贝壳、海星和会发光的小石头。\n" for i in range(1, 121))
    + "  "
)


async def test_first_turn_is_system_plus_transcript(gateway, fake_llm):
    """context-first-turn, context-system-prompt, context-no-injection

    The first request is exactly [system, user]: the system content is the
    instructions verbatim (leading/trailing whitespace, newlines, quotes, emoji
    and ~3000 characters kept) + "\\n\\n" + the voice/output rules (one
    non-empty text, the same in every session), and the user content is the
    transcript the client saw in ...transcription.completed.
    """
    assert len(PERSONA) > 3000
    respond(fake_llm, lambda req: Reply(text="你好呀，我在呢。"))
    ws, _ = await open_session(gateway, instructions=PERSONA)
    try:
        transcript, done, _ = await run_turn(ws, pcm(QUESTION))
        assert done.type == DONE and done.data.get("status") == "completed", done.data
        reqs = fake_llm.chat_requests()
        assert reqs, "no LLM request"
        for req in reqs:  # including a superseded speculative request, if any
            persona, _ = assert_single_system(req, PERSONA)
            assert persona == PERSONA
            assert [m.get("role") for m in req.messages] == ["system", "user"]
        assert reqs[-1].messages == [system_msg(PERSONA), user_msg(transcript)]
    finally:
        await ws.close()


NEUTRAL_CASES = [
    pytest.param({"drop": ("instructions",)}, id="missing"),
    pytest.param({"instructions": ""}, id="empty"),
    pytest.param({"instructions": " \t\n\u3000 \r\n"}, id="whitespace-incl-ideographic-space"),
    pytest.param({"instructions": None}, id="null"),
    pytest.param({"instructions": 123}, id="number"),
]


async def persona_rules(gateway, fake_llm: FakeLLM) -> str:
    """The rules text a session with real instructions gets.

    Learned from an earlier test in this process when there was one;
    otherwise from one turn of a throwaway session.
    """
    if "persona_rules" not in _SEEN:
        instructions = "你是溟月，一只温柔的小鲸鱼。"
        respond(fake_llm, lambda req: Reply(text=""))
        start = len(fake_llm.chat_requests())
        ws, _ = await open_session(gateway, instructions=instructions)
        try:
            await run_turn(ws, pcm(HAOBA))
            reqs = chat_since(fake_llm, start)
            assert reqs, "no LLM request"
            for req in reqs:
                assert_single_system(req, instructions)
        finally:
            await ws.close()
    assert "persona_rules" in _SEEN
    return _SEEN["rules"]


@pytest.mark.parametrize("fields", NEUTRAL_CASES)
async def test_blank_instructions_get_neutral_prompt(gateway, fake_llm, fields):
    """context-neutral-prompt

    Blank, missing, null or non-string instructions give a neutral one-line
    persona + "\\n\\n" + the same rules a session with real instructions gets.
    Every such case gets the same neutral persona (docs/PLAN.md §8.2 has
    "你是一个语音助手。"; the wording is not frozen); it is never a repr of the
    value and never a character from another session.
    """
    rules = await persona_rules(gateway, fake_llm)
    respond(fake_llm, lambda req: Reply(text=""))  # empty reply: no TTS needed
    start = len(fake_llm.chat_requests())
    ws, _ = await open_session(gateway, **fields)
    try:
        await run_turn(ws, pcm(HAOBA))
        reqs = chat_since(fake_llm, start)
        assert reqs, "no LLM request"
        for req in reqs:
            persona, got_rules = assert_single_system(req, NEUTRAL)
            assert got_rules == rules, "the neutral prompt carries other rules than a real persona"
            for token in ("None", "null", "123", "溟月", "小橘"):
                assert token not in persona, f"neutral persona {persona!r} contains {token!r}"
    finally:
        await ws.close()


# ---------------------------------------------------------------------------
# History accumulation
# ---------------------------------------------------------------------------

ACCUMULATE_REPLIES = [
    "你好呀，**今天**过得很开心！",
    "明天北京晴，最高二十度。",
    "不客气呀。",
]


async def test_history_accumulates_across_turns(gateway, fake_llm):
    """context-accumulates, context-system-stable, context-no-injection

    Turn N sends [system, u1, a1, ..., uN].  Each user entry is the turn's
    transcript; each assistant entry is the full streamed reply text exactly as
    response.output_text.done carried it (raw: markdown is not cleaned out),
    with only role and content.  The system message is byte-identical on every
    request and there is nothing else in the list.
    """
    instructions = "你是溟月，一只温柔的小鲸鱼。"
    respond(fake_llm, lambda req: Reply(text=ACCUMULATE_REPLIES[min(user_count(req), 3) - 1]))
    ws, _ = await open_session(gateway, instructions=instructions)
    try:
        expected: list[dict[str, Any]] = []
        systems: list[str] = []
        for turn, audio in enumerate((QUESTION, WEATHER, HAOBA)):
            start = len(fake_llm.chat_requests())
            n = ws.index()
            transcript, done, _ = await run_turn(ws, pcm(audio))
            assert done.type == DONE and done.data.get("status") == "completed", done.data
            text_done = await ws.wait_for(TEXT_DONE, after=n, timeout=5)
            assert text_done.data.get("text") == ACCUMULATE_REPLIES[turn]
            reqs = chat_since(fake_llm, start)
            assert reqs, f"turn {turn + 1}: no LLM request"
            for req in reqs:
                assert_single_system(req, instructions)
                systems.append(req.messages[0]["content"])
            served = reqs[-1]
            expected.append(user_msg(transcript))
            assert served.messages == [system_msg(instructions), *expected], (
                f"turn {turn + 1} messages: {json.dumps(served.messages[1:], ensure_ascii=False)}"
            )
            expected.append(assistant_msg(text_done.data["text"]))
        assert len(set(systems)) == 1
    finally:
        await ws.close()


# ---------------------------------------------------------------------------
# Tool hops in the context
# ---------------------------------------------------------------------------


async def test_tool_hop_messages_in_next_request(gateway, fake_llm):
    """context-tool-hop-messages

    A hop is recorded as {role:assistant, content:<text or null>,
    tool_calls:[{id, type:function, function:{name, arguments}}]} followed by
    one {role:tool, tool_call_id, content:<client result>} per call, in call
    order.  ids and argument strings are the provider's, unchanged.  The chain
    stays in history for the next user turn.  An empty client result is still
    sent as non-empty content.
    """
    instructions = "你是溟月。"
    weather_args = {"city": "北京"}

    def reply(req: RecordedRequest) -> Reply:
        if user_count(req) >= 2:
            return Reply(text="好的。")
        hop = hop_of(req)
        if hop == 0:
            return Reply(
                text="",
                tool_calls=[
                    ToolCallSpec("get_weather", weather_args, call_id="call_ctx_w"),
                    ToolCallSpec("get_time", {}, call_id="call_ctx_t"),
                ],
            )
        if hop == 1:
            return Reply(text="我再看看。", tool_calls=[ToolCallSpec("get_weather", {"city": "上海"}, call_id="call_ctx_w2")])
        return Reply(text="北京晴，上海有雨。")

    results = {"call_ctx_w": "晴，二十五度。", "call_ctx_t": "", "call_ctx_w2": "小雨。"}
    respond(fake_llm, reply)
    ws, _ = await open_session(gateway, instructions=instructions, tools=[WEATHER_TOOL, TIME_TOOL])
    try:
        start = len(fake_llm.chat_requests())
        transcript, done, batches = await run_turn(ws, pcm(WEATHER), tool_result=lambda cid, name: results[cid])
        assert done.type == DONE and done.data.get("status") == "completed", done.data
        assert [[i["call_id"] for i in b["items"]] for b in batches] == [["call_ctx_w", "call_ctx_t"], ["call_ctx_w2"]]
        reqs = chat_since(fake_llm, start)
        by_hop = {hop_of(r): r for r in reqs}
        assert set(by_hop) == {0, 1, 2}, [hop_of(r) for r in reqs]

        hop2 = by_hop[2].messages
        assert_single_system(by_hop[2], instructions)
        assert hop2[1] == user_msg(transcript)

        a0 = hop2[2]
        assert a0["role"] == "assistant"
        assert a0.get("content") in (None, ""), a0
        assert a0["tool_calls"] == [
            {"id": "call_ctx_w", "type": "function",
             "function": {"name": "get_weather", "arguments": json.dumps(weather_args, ensure_ascii=False)}},
            {"id": "call_ctx_t", "type": "function", "function": {"name": "get_time", "arguments": "{}"}},
        ]
        t_w, t_t = hop2[3], hop2[4]
        assert t_w["role"] == "tool" and t_w["tool_call_id"] == "call_ctx_w"
        assert t_w["content"] == "晴，二十五度。"
        assert t_w.get("name", "get_weather") == "get_weather"
        assert t_t["role"] == "tool" and t_t["tool_call_id"] == "call_ctx_t"
        assert isinstance(t_t["content"], str) and t_t["content"].strip(), "empty tool result sent as empty content"
        assert t_t.get("name", "get_time") == "get_time"

        a1 = hop2[5]
        assert a1["role"] == "assistant" and a1["content"] == "我再看看。"
        assert a1["tool_calls"] == [
            {"id": "call_ctx_w2", "type": "function",
             "function": {"name": "get_weather", "arguments": json.dumps({"city": "上海"}, ensure_ascii=False)}},
        ]
        t_w2 = hop2[6]
        assert t_w2["role"] == "tool" and t_w2["tool_call_id"] == "call_ctx_w2" and t_w2["content"] == "小雨。"
        assert len(hop2) == 7

        # The hop-1 request is a prefix of the hop-2 one.
        assert by_hop[1].messages == hop2[:5]

        # Next user turn: the whole chain + the final answer stay in history.
        start = len(fake_llm.chat_requests())
        transcript2, done2, _ = await run_turn(ws, pcm(HAOBA))
        assert done2.type == DONE and done2.data.get("status") == "completed"
        served = chat_since(fake_llm, start)[-1]
        assert served.messages == [*hop2, assistant_msg("北京晴，上海有雨。"), user_msg(transcript2)]
    finally:
        await ws.close()


# ---------------------------------------------------------------------------
# History window
# ---------------------------------------------------------------------------

# Hops per turn kind: n > 0 = a hop with n tool calls, 0 = the final text hop.
WINDOW_PLANS: dict[str, list[int]] = {
    "two_calls": [2, 0],  # u, A(2 calls), T, T, a
    "plain": [0],  # u, a
    "chain": [1, 1, 0],  # u, A, T, A, T, a
    "text_call": [1, 0],  # u, A(text + call), T, a
}
WINDOW_CYCLE = ["two_calls", "plain", "chain", "text_call"]
WINDOW_TURNS = 19  # ~81 history entries; tool turns slide out of the window
WINDOW_FINAL_TEXT = "好的。"
WINDOW_PRE_TEXT = "我查一下。"


def _norm(m: dict[str, Any]) -> tuple:
    calls = tuple(
        (c.get("id"), (c.get("function") or {}).get("name"), (c.get("function") or {}).get("arguments"))
        for c in (m.get("tool_calls") or [])
    )
    return (m.get("role"), m.get("content") or "", calls, m.get("tool_call_id") or "")


def _assert_chain_valid(req: RecordedRequest) -> None:
    hist = history(req)
    assert hist, "empty history"
    assert hist[0].get("role") != "tool", f"window starts with an orphan tool message: {hist[0]}"
    open_ids: set[str] = set()
    for m in hist:
        if m.get("role") == "assistant":
            open_ids = {c.get("id") for c in (m.get("tool_calls") or [])}
        elif m.get("role") == "tool":
            assert m.get("tool_call_id") in open_ids, f"tool message without its tool_calls: {m}"
        else:
            open_ids = set()


async def test_history_window_caps_at_about_60_messages(gateway, fake_llm):
    """context-window-60, context-trim-drops-leading-tool, context-system-stable, context-no-injection

    A long, tool-heavy conversation (19 user turns, ~81 history entries):
    every request is [system] + a contiguous suffix of the real conversation.
    Up to 60 entries nothing is dropped; past that the window holds roughly
    the last 60 (bounds 54..62 so a port that trims exactly at 60, or at turn
    boundaries, passes), the oldest entries are gone, nothing is summarized,
    and the window never starts with a tool message whose assistant.tool_calls
    was trimmed away.
    """
    instructions = "你是溟月。"
    state = {"turn": 0}

    def call_id(turn: int, hop: int, i: int) -> str:
        return f"call_w{turn}_h{hop}_{i}"

    def reply(req: RecordedRequest) -> Reply:
        turn = state["turn"]
        plan = WINDOW_PLANS[WINDOW_CYCLE[turn % len(WINDOW_CYCLE)]]
        hop = min(hop_of(req), len(plan) - 1)
        n = plan[hop]
        if n == 0:
            return Reply(text=WINDOW_FINAL_TEXT)
        text = WINDOW_PRE_TEXT if WINDOW_CYCLE[turn % len(WINDOW_CYCLE)] == "text_call" else ""
        calls = [
            ToolCallSpec("get_weather" if i == 0 else "get_time", {"city": "北京"} if i == 0 else {},
                         call_id=call_id(turn, hop, i))
            for i in range(n)
        ]
        return Reply(text=text, tool_calls=calls)

    def result(cid: str, name: str) -> str:
        return f"{name}结果{cid[5:]}"

    respond(fake_llm, reply)
    ws, _ = await open_session(gateway, instructions=instructions, tools=[WEATHER_TOOL, TIME_TOOL])
    full: list[tuple] = []
    checked = 0
    over_cap = 0
    min_len, max_len = 10**9, 0
    try:
        for turn in range(WINDOW_TURNS):
            state["turn"] = turn
            kind = WINDOW_CYCLE[turn % len(WINDOW_CYCLE)]
            plan = WINDOW_PLANS[kind]
            start = len(fake_llm.chat_requests())
            transcript, done, _ = await run_turn(ws, pcm(HAOBA if turn % 2 else PHASE5), tool_result=result)
            assert done.type == DONE and done.data.get("status") == "completed", (turn, done.data)

            # Expected entries of this turn and the prefix each hop request must see.
            base = len(full)
            full.append(_norm(user_msg(transcript)))
            prefix_end = [len(full)]
            for hop, n in enumerate(plan):
                if n == 0:
                    full.append(_norm(assistant_msg(WINDOW_FINAL_TEXT)))
                    break
                text = WINDOW_PRE_TEXT if kind == "text_call" else ""
                calls = [
                    {"id": call_id(turn, hop, i), "type": "function",
                     "function": {"name": "get_weather" if i == 0 else "get_time",
                                  "arguments": json.dumps({"city": "北京"} if i == 0 else {}, ensure_ascii=False)}}
                    for i in range(n)
                ]
                full.append(_norm({"role": "assistant", "content": text, "tool_calls": calls}))
                for i in range(n):
                    cid = call_id(turn, hop, i)
                    full.append(_norm({"role": "tool", "tool_call_id": cid,
                                       "content": result(cid, "get_weather" if i == 0 else "get_time")}))
                prefix_end.append(len(full))
            assert len(prefix_end) == len(plan)

            reqs = chat_since(fake_llm, start)
            for req in reqs:
                assert_single_system(req, instructions)
                _assert_chain_valid(req)
                assert len(history(req)) <= 62, f"window too large: {len(history(req))}"
            served: dict[int, RecordedRequest] = {}
            for req in reqs:
                served[hop_of(req)] = req  # the last request of each hop served it
            assert sorted(served) == list(range(len(plan))), (turn, kind, [hop_of(r) for r in reqs])
            for hop, req in served.items():
                expected = full[: prefix_end[hop]]
                got = [_norm(m) for m in history(req)]
                assert got == expected[-len(got):], (
                    f"turn {turn} hop {hop}: request history is not a suffix of the conversation"
                )
                if len(expected) <= 60:
                    assert len(got) == len(expected), (
                        f"turn {turn} hop {hop}: dropped history below the cap ({len(got)} < {len(expected)})"
                    )
                else:
                    over_cap += 1
                    assert 54 <= len(got) <= 62, f"turn {turn} hop {hop}: window {len(got)} outside 54..62"
                    assert len(got) < len(expected)
                    min_len = min(min_len, len(got))
                    max_len = max(max_len, len(got))
                checked += 1
            assert len(full) == base + 1 + sum(1 + n if n else 1 for n in plan)
        assert len(full) > 75, len(full)
        assert over_cap >= 8, over_cap
        # The oldest turns (their tool call ids are unique) are gone.
        last_body = json.dumps(fake_llm.chat_requests()[-1].messages, ensure_ascii=False)
        assert "call_w0_" not in last_body and "call_w2_" not in last_body
        print(f"window: entries={len(full)} checked={checked} over_cap={over_cap} "
              f"len_over_cap={min_len}..{max_len}")
    finally:
        await ws.close()


# context-trim-not-after-final is deliberately NOT frozen.  The Python gateway
# does not trim after the final assistant append, so a speculative request can
# carry 62 history entries while a non-speculative one carries 60.  That
# off-by-two is an implementation accident (a suspected bug in the catalogue);
# the window test above only freezes the 54..62 band, the "nothing dropped up
# to 60" rule and the suffix/no-orphan-tool invariants.


# ---------------------------------------------------------------------------
# What does not enter history
# ---------------------------------------------------------------------------

LONG_REPLY = "好的，我给你讲一个很短的故事。从前有一只小鲸鱼，它住在很深很深的海里，每天都和小鱼们一起玩捉迷藏。"


async def test_interrupted_reply_is_dropped_from_history(gateway, fake_llm):
    """context-interrupted-reply-dropped

    A reply canceled with response.cancel while its audio still plays (after
    every text delta was already streamed) leaves no assistant entry: the next
    request is [system, u1, u2].  The user message of the canceled turn stays.
    """
    respond(fake_llm, lambda req: Reply(text=LONG_REPLY if user_count(req) == 1 else "好的。"))
    ws, _ = await open_session(gateway)
    try:
        n = ws.index()
        await ws.say(pcm(QUESTION))
        asr = await ws.wait_for(COMPLETED, after=n, timeout=60)
        u1 = asr.data["transcript"]
        first_delta = await ws.wait_for(TEXT_DELTA, after=n, timeout=60)
        rid = first_delta.data["response_id"]

        def streamed() -> str:
            return "".join(e.data.get("delta", "") for e in ws.events[n:]
                           if e.type == TEXT_DELTA and e.data.get("response_id") == rid)

        # Wait until the whole reply text has been streamed to the client.
        for _ in range(600):
            if streamed() == LONG_REPLY:
                break
            finished = [e for e in ws.events[n:] if e.type in (TEXT_DONE, DONE) and e.data.get("response_id") == rid]
            assert not finished, "reply finished before it could be interrupted"
            await ws.quiet(0.1)
        assert streamed() == LONG_REPLY
        assert not [e for e in ws.events[n:] if e.type in (TEXT_DONE, DONE) and e.data.get("response_id") == rid], (
            "reply audio already finished; cannot test interruption"
        )
        await ws.send({"type": "response.cancel", "response_id": rid})
        await ws.wait_for(CANCELED, after=n, timeout=10, where=lambda d: d.get("response_id") == rid)
        await ws.quiet(0.5)
        assert not [e for e in ws.events[n:] if e.type == DONE and e.data.get("response_id") == rid]

        start = len(fake_llm.chat_requests())
        u2, done, _ = await run_turn(ws, pcm(HAOBA))
        assert done.type == DONE
        served = chat_since(fake_llm, start)[-1]
        assert_single_system(served, NEUTRAL)
        assert served.messages == [
            system_msg(NEUTRAL),
            user_msg(u1),
            user_msg(u2),
        ], json.dumps(served.messages[1:], ensure_ascii=False)
    finally:
        await ws.close()


async def test_failed_or_empty_reply_keeps_user_message(gateway, fake_llm):
    """context-failed-empty-keeps-user

    An LLM failure (turn 1, non-retryable HTTP 400) and an empty reply (turn 2)
    add no assistant entry but keep the user message: turn 2 sends
    [system, u1, u2] and turn 3 sends [system, u1, u2, u3].
    """

    def reply(req: RecordedRequest) -> Reply:
        k = user_count(req)
        if k == 1:
            return Reply(status=400, error_body='{"error":{"message":"bb: bad request","type":"invalid_request_error"}}')
        if k == 2:
            return Reply(text="")
        return Reply(text="好的。")

    respond(fake_llm, reply)
    ws, _ = await open_session(gateway)
    try:
        u1, done1, _ = await run_turn(ws, pcm(QUESTION))
        assert done1.type == DONE and done1.data.get("status") == "failed", done1.data

        start = len(fake_llm.chat_requests())
        u2, done2, _ = await run_turn(ws, pcm(WEATHER))
        assert done2.type == DONE and done2.data.get("status") != "completed", done2.data
        assert not [e for e in ws.events if e.type == TEXT_DONE and e.data.get("response_id") == done2.data.get("response_id")]
        served2 = chat_since(fake_llm, start)[-1]
        assert_single_system(served2, NEUTRAL)
        system = system_msg(NEUTRAL)
        assert served2.messages == [system, user_msg(u1), user_msg(u2)], json.dumps(served2.messages[1:], ensure_ascii=False)

        start = len(fake_llm.chat_requests())
        u3, done3, _ = await run_turn(ws, pcm(HAOBA))
        assert done3.type == DONE and done3.data.get("status") == "completed", done3.data
        served3 = chat_since(fake_llm, start)[-1]
        assert_single_system(served3, NEUTRAL)
        assert served3.messages == [system, user_msg(u1), user_msg(u2), user_msg(u3)]
    finally:
        await ws.close()


UNRECORDED_GREETING = ("你来啦，", "我在呢。")
UNRECORDED_TEXT_ITEM = "请记住：我的名字叫小明。"
UNRECORDED_TOOL_RESULT = "多云转晴，北风三级。"
# What the fake LLM answers to a request made before the real turn: it must
# never reach the client.
UNRECORDED_LEAK = "这句话不该被说出来。"
# Output events that would carry an answer to the client.
ANSWER_EVENTS = (TEXT_DELTA, TEXT_DONE, TOOL_CALLS, "response.output_audio.started", "response.output_audio.delta")


async def test_greeting_stop_and_text_items_never_reach_llm(gateway, fake_llm):
    """context-unrecorded-inputs

    A greeting (speech_text_buffer), a client user-text item, a tool result for
    an unknown call id and an idle stop phrase do not reach the LLM: no chat
    request for them is allowed to complete.  A speculative request on the
    (partial) stop phrase that the gateway aborts before the answer ends is
    tolerated: until the real turn the fake LLM holds every answer back for a
    few seconds, so an aborting gateway has time to abort.  Nothing answered
    for them reaches the client, and none of them is in the history of the next
    real turn, which is exactly [system, user].
    """
    real = {"turn": False}

    def reply(req: RecordedRequest) -> Reply:
        if real["turn"]:
            return Reply(text="好的。")
        return Reply(text=UNRECORDED_LEAK, first_delay_s=5.0)

    respond(fake_llm, reply)
    ws, _ = await open_session(gateway)
    try:
        n = ws.index()
        await ws.send({"type": "speech_text_buffer.append", "speech_id": "bb_greet", "text": UNRECORDED_GREETING[0]})
        await ws.send({"type": "speech_text_buffer.commit", "speech_id": "bb_greet", "text": UNRECORDED_GREETING[1]})
        await ws.wait_for((DONE, CANCELED), after=n, timeout=60)
        after_greeting = ws.index()

        await ws.send({
            "type": "conversation.item.create",
            "items": [{"type": "message", "role": "user",
                       "content": [{"type": "input_text", "text": UNRECORDED_TEXT_ITEM}]}],
        })
        await ws.send({
            "type": "conversation.item.create",
            "items": [{"type": "message", "role": "tool", "call_id": "call_bb_unknown",
                       "content": [{"type": "input_text", "text": UNRECORDED_TOOL_RESULT}]}],
        })
        await ws.quiet(0.5)

        # The stop fixture is marginal for Silero: a too-short segment is
        # reported as transcription.failed (itself an input that must not reach
        # the LLM), so say it again until a transcript comes back.
        for _attempt in range(4):
            n = ws.index()
            await ws.say(pcm(STOP))
            stop = await ws.wait_for((COMPLETED, ASR_FAILED), after=n, timeout=60)
            if stop.type == COMPLETED:
                break
        assert stop.type == COMPLETED, stop.data
        stopped = await ws.wait_for(DONE, after=n, timeout=30)
        assert stopped.data.get("status") == "stopped", (stop.data, stopped.data)
        await ws.quiet(0.5)

        pre = fake_llm.chat_requests()
        kept = [r for r in pre if not r.aborted]
        assert kept == [], (
            "greeting/text item/tool result/stop phrase/short segment reached the LLM "
            f"(completed={[r.completed for r in kept]}): "
            + json.dumps([r.messages[1:] for r in kept], ensure_ascii=False)[:800]
        )
        for r in pre:  # aborted speculation: the (partial) stop phrase alone
            assert [m.get("role") for m in r.messages] == ["system", "user"], json.dumps(r.messages[1:], ensure_ascii=False)
            body = json.dumps(r.body, ensure_ascii=False)
            for text in (*UNRECORDED_GREETING, UNRECORDED_TEXT_ITEM, UNRECORDED_TOOL_RESULT):
                assert text not in body, f"{text!r} reached the LLM"
        leaked = [e for e in ws.events[after_greeting:] if e.type in ANSWER_EVENTS]
        assert not leaked, f"an answer reached the client without a user turn: {[e.type for e in leaked]}"

        real["turn"] = True
        start = len(fake_llm.chat_requests())
        transcript, done, _ = await run_turn(ws, pcm(HAOBA))
        assert done.type == DONE and done.data.get("status") == "completed"
        reqs = chat_since(fake_llm, start)
        assert reqs
        for req in reqs:  # including a superseded speculative request, if any
            assert_single_system(req, NEUTRAL)
            assert [m.get("role") for m in req.messages] == ["system", "user"], (
                json.dumps(req.messages[1:], ensure_ascii=False)
            )
        assert reqs[-1].messages == [system_msg(NEUTRAL), user_msg(transcript)]
        texts = [json.dumps(e.data, ensure_ascii=False) for e in ws.events if e.type in (TEXT_DELTA, TEXT_DONE)]
        assert not [t for t in texts if UNRECORDED_LEAK[:4] in t], "an aborted answer reached the client"
    finally:
        await ws.close()


# ---------------------------------------------------------------------------
# Per-session state
# ---------------------------------------------------------------------------


async def test_persona_history_and_tools_are_per_session(gateway, fake_llm):
    """context-persona-per-session

    Session A (persona A, one tool) has two turns.  A new connection with
    persona B and no tools starts from scratch: its first request is
    [system(B), user] and declares no tools.  Both sessions get the same
    rules text after their persona.
    """
    persona_a = "你是溟月，一只小鲸鱼。"
    persona_b = "你是小橘，一只橘猫。"
    respond(fake_llm, lambda req: Reply(text="好的。"))
    ws, _ = await open_session(gateway, instructions=persona_a, tools=[WEATHER_TOOL])
    try:
        for audio in (HAOBA, PHASE5):
            _, done, _ = await run_turn(ws, pcm(audio))
            assert done.type == DONE and done.data.get("status") == "completed"
        last_a = fake_llm.chat_requests()[-1]
        _, rules_a = assert_single_system(last_a, persona_a)
        assert len(last_a.messages) == 4
        assert [t["function"]["name"] for t in last_a.body.get("tools", [])] == ["get_weather"]
    finally:
        await ws.close()

    start = len(fake_llm.chat_requests())
    ws, _ = await open_session(gateway, instructions=persona_b)
    try:
        transcript, done, _ = await run_turn(ws, pcm(HAOBA))
        assert done.type == DONE and done.data.get("status") == "completed"
        reqs = chat_since(fake_llm, start)
        assert reqs
        for req in reqs:  # including a superseded speculative request, if any
            _, rules_b = assert_single_system(req, persona_b)
            assert rules_b == rules_a, "the rules text differs between sessions/personas"
            assert [m.get("role") for m in req.messages] == ["system", "user"], (
                json.dumps(req.messages, ensure_ascii=False)[:500]
            )
            assert persona_a not in json.dumps(req.body, ensure_ascii=False)
            assert not req.body.get("tools"), req.body.get("tools")
        assert reqs[-1].messages == [system_msg(persona_b), user_msg(transcript)]
    finally:
        await ws.close()


# ---------------------------------------------------------------------------
# Voice resolution (session.created)
# ---------------------------------------------------------------------------


def _registry(gateway) -> dict[str, Any]:
    r = gateway.get("/voices", headers={"Authorization": f"Bearer {gateway.token}"})
    assert r.status_code == 200, r.text
    return r.json()


def _without_voice(body_audio: dict[str, Any]) -> dict[str, Any]:
    audio = json.loads(json.dumps(body_audio))
    audio["output"].pop("voice", None)
    return audio


VOICE_GREETING = "你好呀，今天想聊点什么呢？"


def output_pcm(ws: Ws, response_id: str) -> bytes:
    """The response's output audio (PCM16 24 kHz), in arrival order."""
    return b"".join(
        base64.b64decode(e.data.get("delta", ""))
        for e in ws.events
        if e.type == "response.output_audio.delta" and e.data.get("response_id") == response_id
    )


VOICE_CASES = [
    # (id, how to build the voice value from the registry, expect fallback)
    pytest.param("known", False, id="known-non-default"),
    pytest.param("default", False, id="default-id"),
    pytest.param("missing", False, id="missing"),
    pytest.param(None, False, id="null"),
    pytest.param("", False, id="empty"),
    pytest.param("   ", False, id="whitespace"),
    pytest.param("no_such_voice_v9", True, id="unknown"),
    pytest.param(123, True, id="number"),
]


@pytest.mark.parametrize(("requested", "fallback"), VOICE_CASES)
async def test_session_voice_resolution(gateway, requested, fallback):
    """session-voice-resolution

    session.created.session reports the resolved voice: a registered id is used
    as is (voice_fallback=false); missing, null, empty or blank means the
    registry default without the fallback flag; any other value (an unknown id,
    a number) gives the default with voice_fallback=true.  voice_name is the
    registry display name of the resolved voice (GET /voices).  The session
    then speaks: a greeting comes back as speech of plausible length.

    Not checked: that the audio is in the resolved voice.  The registered
    voices are clones of one character; measured on the Python gateway, their
    F0 and long-term spectrum differ less than one voice varies between
    syntheses (汐汐, "音调偏高", has a median F0 2% below the default over three
    long texts and 2-10% above it over five short ones; the default itself
    moved 7% between two syntheses of the same texts), so no simple audio
    measure tells them apart reliably.
    """
    registry = _registry(gateway)
    default_id = registry["default"]
    names = {v["id"]: v["name"] for v in registry["voices"]}
    audio = default_session()["audio"]
    if requested == "known":
        others = [vid for vid in names if vid != default_id]
        voice: Any = others[0] if others else default_id
        expected_id = voice
    elif requested == "default":
        voice = expected_id = default_id
    else:
        voice = requested
        expected_id = default_id
    if requested == "missing":
        audio = _without_voice(audio)
    else:
        audio = json.loads(json.dumps(audio))
        audio["output"]["voice"] = voice
    ws, created = await open_session(gateway, audio=audio)
    try:
        session = created["session"]
        assert session.get("voice") == expected_id, session
        assert session.get("voice_name") == names[expected_id], session
        assert session.get("voice_fallback") is fallback, session

        n = ws.index()
        rid = await ws.greet(VOICE_GREETING, speech_id="bb_ctx_voice")
        done = await ws.wait_for((DONE, CANCELED), after=n, timeout=60, where=lambda d: d.get("response_id") == rid)
        assert done.type == DONE and done.data.get("status") == "completed", done.data
        assert_speech_like(output_pcm(ws, rid), VOICE_GREETING)
    finally:
        await ws.close()


# ---------------------------------------------------------------------------
# TTS failure (needs a TTS worker that fails; must run last: restarts gateway)
# ---------------------------------------------------------------------------


# The failing TTS stub is conftest's session fixture ``failing_tts``
# (harness.FailingTTS); the C++ server ignores ECHOBRIDGE_TTS_URL and fails
# TTS through its test-only ECHOBRIDGE_FAULT_INJECT=tts_fail instead (the
# Python gateway ignores that key).


@pytest.fixture
def tts_down_gateway(start_gateway, failing_tts):
    return start_gateway({"ECHOBRIDGE_TTS_URL": failing_tts.url, "ECHOBRIDGE_FAULT_INJECT": "tts_fail"})


def _skip_unless_tts_failed(gw: Gateway, done: Event) -> None:
    if done.data.get("status") != "failed" and gw.fault_inject() != "tts_fail":
        pytest.skip("TTS fault could not be injected via ECHOBRIDGE_TTS_URL or ECHOBRIDGE_FAULT_INJECT on this target")
    # injected through the switch: a turn that did not fail is a failure, not a skip
    assert done.data.get("status") == "failed", done.data


TTS_FAIL_REPLY = "今天天气不错，适合出门散步，记得带上水。"


async def test_tts_failure_keeps_reply_text_in_history(tts_down_gateway, fake_llm):
    """context-tts-failure-keeps-text

    When TTS fails, the reply the model generated (the whole text, including
    the part after the clause that failed) still enters history as an
    assistant entry, so the next request is [system, u1, a1, u2].
    """
    respond(fake_llm, lambda req: Reply(text=TTS_FAIL_REPLY if user_count(req) == 1 else "好的。"))
    ws, _ = await open_session(tts_down_gateway)
    try:
        u1, done1, _ = await run_turn(ws, pcm(QUESTION))
        _skip_unless_tts_failed(tts_down_gateway, done1)
        start = len(fake_llm.chat_requests())
        u2, _, _ = await run_turn(ws, pcm(HAOBA))
        served = chat_since(fake_llm, start)[-1]
        msgs = served.messages
        assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"], json.dumps(msgs[1:], ensure_ascii=False)
        assert msgs[1] == user_msg(u1)
        assert (msgs[2].get("content") or "").strip() == TTS_FAIL_REPLY
        assert not msgs[2].get("tool_calls")
        assert msgs[3] == user_msg(u2)
    finally:
        await ws.close()


async def test_tts_failure_keeps_tool_calls_and_runs_tools(tts_down_gateway, fake_llm):
    """context-tts-failure-keeps-text

    TTS fails on the text that precedes a tool call: the tool still runs (the
    client gets response.function_call_arguments.done), and the next user turn
    sends the text + tool_calls assistant entry followed by the tool result.
    """

    def reply(req: RecordedRequest) -> Reply:
        if user_count(req) == 1 and hop_of(req) == 0:
            return Reply(text="我查一下。", tool_calls=[ToolCallSpec("get_weather", {"city": "北京"}, call_id="call_ctx_tts")])
        return Reply(text="好的。")

    respond(fake_llm, reply)
    ws, _ = await open_session(tts_down_gateway, tools=[WEATHER_TOOL])
    try:
        u1, done1, batches = await run_turn(ws, pcm(WEATHER), tool_result=lambda cid, name: "晴。")
        _skip_unless_tts_failed(tts_down_gateway, done1)
        assert [[i["call_id"] for i in b["items"]] for b in batches] == [["call_ctx_tts"]]
        start = len(fake_llm.chat_requests())
        u2, _, _ = await run_turn(ws, pcm(HAOBA))
        msgs = chat_since(fake_llm, start)[-1].messages
        assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "user"], (
            json.dumps(msgs[1:], ensure_ascii=False)
        )
        assert msgs[1] == user_msg(u1)
        assert (msgs[2].get("content") or "").strip() == "我查一下。"
        assert msgs[2]["tool_calls"] == [
            {"id": "call_ctx_tts", "type": "function",
             "function": {"name": "get_weather", "arguments": json.dumps({"city": "北京"}, ensure_ascii=False)}},
        ]
        assert msgs[3]["tool_call_id"] == "call_ctx_tts" and msgs[3]["content"] == "晴。"
        assert msgs[4] == user_msg(u2)
    finally:
        await ws.close()
