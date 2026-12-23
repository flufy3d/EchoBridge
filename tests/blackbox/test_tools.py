"""Black-box contract: client-side tools (function calling) over the realtime WS.

The app declares tools in Doubao format in ``session.create``; the gateway
forwards them to the OpenAI-compatible LLM, relays the model's calls to the
client as ``response.function_call_arguments.done``, waits for the client's
``conversation.item.create`` results and runs the next LLM hop.  The gateway
never executes a tool itself.

Everything here goes through the WebSocket and the fake LLM only.  The fake LLM
answers by (user turn, tool hop) read from the request itself, so a duplicated
speculative request for the same hop gets the same scripted answer.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest
import pytest_asyncio

from .harness import MIXED_SETTINGS, FakeLLM, RecordedRequest, Reply, ToolCallSpec, Ws, load_pcm16k

FC = "response.function_call_arguments.done"
ASR_DONE = "conversation.item.input_audio_transcription.completed"

WEATHER = "blackbox-audio/weather.wav"  # "明天北京的天气怎么样？"
QUESTION = "blackbox-audio/question.wav"  # "你好呀，今天过得怎么样？"

# Doubao/Volc session.tools, as the app and scripts/bench_gateway.py send them.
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
GET_TIME = {
    "type": "function",
    "name": "get_time",
    "description": "获取当前时间",
    "parameters": {"type": "object", "properties": {}},
}
SET_REMINDER = {
    "type": "function",
    "name": "set_reminder",
    "description": "设置提醒",
    "parameters": {
        "type": "object",
        "properties": {"text": {"type": "string"}, "minutes": {"type": "integer"}},
        "required": ["text", "minutes"],
    },
}
ASK_EXPERT = {
    "type": "function",
    "name": "ask_expert",
    "description": "请教专家",
    "parameters": {"type": "object", "properties": {"question": {"type": "string"}}},
}
TOOLS = [SET_EMOTION, GET_TIME, SET_REMINDER, ASK_EXPERT]

# ECHOBRIDGE_TOOL_TIMEOUT_S is part of the env contract; a short value keeps the
# timeout tests fast.  These tests, then the TTS-failure test, run last so the
# pool restarts only twice.
TOOL_TIMEOUT_S = float(MIXED_SETTINGS["ECHOBRIDGE_TOOL_TIMEOUT_S"])

# docs/PLAN.md §4.3 / §10: response.canceled < 300 ms after response.cancel.
CANCEL_BOUND_S = 0.3

TERMINAL = ("response.done", "response.canceled")


# ---------------------------------------------------------------------------
# Helpers (local to this file)
# ---------------------------------------------------------------------------


def turn_of(req: RecordedRequest) -> int:
    """1-based user turn a chat request belongs to (number of user messages)."""
    return sum(1 for m in req.messages if m.get("role") == "user")


def hop_of(req: RecordedRequest) -> int:
    """0-based tool hop: assistant tool_call messages after the last user message."""
    msgs = req.messages
    last_user = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
    return sum(
        1 for m in msgs[last_user + 1 :] if m.get("role") == "assistant" and m.get("tool_calls")
    )


def local_turn_index(fake_llm: FakeLLM, req: RecordedRequest) -> int:
    """1-based turn index within the current test (independent of MemKernel's
    process-wide cross-session live window, which intentionally retains prior
    turns across WebSocket reconnects)."""
    reqs = fake_llm.chat_requests()
    turn = 0
    for r in reqs:
        if hop_of(r) == 0:
            turn += 1
        if r is req:
            return max(turn, 1)
    # If called before req was appended, count hop==0 transitions seen so far.
    return turn + (1 if hop_of(req) == 0 else 0) or 1


def script_router(
    fake_llm: FakeLLM, table: dict[tuple[int, int], Reply], copies: int = 24
) -> None:
    """Answer each chat request by its (test-local turn, hop); unknown keys get a short text."""
    fallback = Reply(text="好的。")

    def route(req: RecordedRequest) -> Reply:
        return table.get((local_turn_index(fake_llm, req), hop_of(req)), fallback)

    fake_llm.script(*([route] * copies))


def requests_for(fake_llm: FakeLLM, turn: int, hop: int | None = None) -> list[RecordedRequest]:
    return [
        r
        for r in fake_llm.chat_requests()
        if local_turn_index(fake_llm, r) == turn and (hop is None or hop_of(r) == hop)
    ]


def rid(event: Any) -> Any:
    data = event.data if hasattr(event, "data") else event
    return data.get("response_id")


def pos(ws: Ws, event: Any) -> int:
    for i, e in enumerate(ws.events):
        if e is event:
            return i
    raise ValueError("event not recorded")


def tool_item(call_id: str, content: Any) -> dict[str, Any]:
    """One tool result in the app's format; a plain string becomes one input_text part."""
    if isinstance(content, str):
        content = [{"type": "input_text", "text": content}]
    return {"type": "message", "role": "tool", "call_id": call_id, "content": content}


async def send_results(ws: Ws, items: list[dict[str, Any]]) -> float:
    return await ws.send(
        {"type": "conversation.item.create", "event_id": "bb_tool_result", "items": items}
    )


async def speak(ws: Ws, name: str = WEATHER) -> tuple[int, str]:
    """Say one utterance; return (event index before it, final transcript)."""
    n = ws.index()
    await ws.say(load_pcm16k(name))
    asr = await ws.wait_for(ASR_DONE, after=n, timeout=30)
    transcript = asr.data.get("transcript", "")
    assert isinstance(transcript, str) and transcript.strip()
    return n, transcript


def response_scoped(events: list[Any]) -> list[Any]:
    return [e for e in events if e.type.startswith("response.")]


def tool_messages(req: RecordedRequest) -> dict[str, dict[str, Any]]:
    return {
        m.get("tool_call_id"): m for m in req.messages if m.get("role") == "tool"
    }


def last_assistant_with_calls(req: RecordedRequest) -> tuple[int, dict[str, Any]]:
    for i in range(len(req.messages) - 1, -1, -1):
        m = req.messages[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            return i, m
    raise AssertionError(f"no assistant tool_calls message in {req.messages}")


def calls_by_name(assistant: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["function"]["name"]: c for c in assistant["tool_calls"]}


def check_fc_item_shape(item: dict[str, Any]) -> None:
    assert isinstance(item.get("call_id"), str) and item["call_id"], item
    assert isinstance(item.get("name"), str) and item["name"], item
    assert isinstance(item.get("arguments"), str), item


def assert_tool_chain_valid(messages: list[dict[str, Any]]) -> None:
    """The OpenAI history rule: every assistant tool_calls message is followed
    directly by exactly one role=tool message per call id, each with non-empty
    content, and no role=tool message stands anywhere else (no orphans)."""
    dump = json.dumps(messages, ensure_ascii=False)
    i = 0
    while i < len(messages):
        m = messages[i]
        assert m.get("role") != "tool", f"orphan tool message at {i}: {dump}"
        if m.get("role") == "assistant" and m.get("tool_calls"):
            ids = [c.get("id") for c in m["tool_calls"]]
            assert all(isinstance(c, str) and c for c in ids) and len(set(ids)) == len(ids), dump
            j = i + 1
            answered = []
            while j < len(messages) and messages[j].get("role") == "tool":
                content = messages[j].get("content")
                assert isinstance(content, str) and content.strip(), f"empty tool result: {dump}"
                answered.append(messages[j].get("tool_call_id"))
                j += 1
            assert sorted(answered) == sorted(ids), f"tool results {answered} != calls {ids}: {dump}"
            i = j
            continue
        i += 1


@pytest_asyncio.fixture
async def timeout_ws(start_gateway):
    """A client of a gateway started with a short ECHOBRIDGE_TOOL_TIMEOUT_S."""
    gw = start_gateway(MIXED_SETTINGS)
    client = await Ws.connect(gw)
    yield client
    await client.close()


# ---------------------------------------------------------------------------
# Tool declaration -> OpenAI tools
# ---------------------------------------------------------------------------


async def test_session_tools_are_sent_to_llm_as_openai_function_tools(ws, fake_llm):
    """tools-convert: Doubao session.tools become OpenAI function tools.

    Order is kept, names are stripped, ask_expert / unnamed / non-object items are
    dropped, missing parameters become an empty object schema, and tool_choice
    is auto.
    """
    declared = [
        dict(SET_EMOTION, x_vendor_flag=True),
        ASK_EXPERT,
        {"type": "function", "name": "  get_time  ", "description": "获取当前时间",
         "parameters": "not-an-object"},
        {"type": "function", "name": "", "description": "blank name"},
        {"type": "function", "name": "   ", "description": "whitespace name"},
        {"type": "function", "description": "no name"},
        "not-an-object",
        {"type": "function", "name": "take_photo"},
    ]
    await ws.session_create(tools=declared)
    script_router(fake_llm, {(1, 0): Reply(text="好的。")})
    n, _ = await speak(ws)
    done = await ws.wait_done(after=n, timeout=60)
    assert done.type == "response.done" and done.data.get("status") == "completed"

    req = requests_for(fake_llm, 1)[-1]
    body = req.body
    tools = body.get("tools")
    assert isinstance(tools, list), body
    assert [t.get("function", {}).get("name") for t in tools] == [
        "set_emotion", "get_time", "take_photo",
    ]
    for t in tools:
        # Nested OpenAI shape; the flat Doubao keys and vendor extras stay behind.
        assert t.get("type") == "function", t
        assert isinstance(t.get("function"), dict), t
        assert not {"name", "description", "parameters", "x_vendor_flag"} & set(t), t
        assert "x_vendor_flag" not in t["function"] and "type" not in t["function"], t
    set_emotion, get_time, take_photo = (t["function"] for t in tools)
    assert set_emotion["description"] == SET_EMOTION["description"]
    assert set_emotion["parameters"] == SET_EMOTION["parameters"]
    assert get_time["description"] == "获取当前时间"
    for fn in (get_time, take_photo):
        params = fn.get("parameters")
        assert isinstance(params, dict) and params.get("type") == "object", fn
        assert params.get("properties", {}) == {}, fn
    assert take_photo.get("description", "") == ""
    assert body.get("tool_choice", "auto") == "auto"


@pytest.mark.parametrize(
    "declared",
    [pytest.param([], id="empty"), pytest.param([ASK_EXPERT], id="only-ask_expert")],
)
async def test_no_usable_tools_means_no_tools_in_llm_request(ws, fake_llm, declared):
    """tools-convert: with no usable tools the request carries neither tools nor tool_choice."""
    await ws.session_create(tools=declared)
    script_router(fake_llm, {(1, 0): Reply(text="好的。")})
    n, _ = await speak(ws)
    done = await ws.wait_done(after=n, timeout=60)
    assert done.type == "response.done" and done.data.get("status") == "completed"
    for req in requests_for(fake_llm, 1):
        assert not req.body.get("tools"), req.body.get("tools")
        assert "tool_choice" not in req.body, req.body


# ---------------------------------------------------------------------------
# Function call event and hop flow
# ---------------------------------------------------------------------------


async def test_function_call_event_lists_all_calls_of_a_hop(ws, fake_llm):
    """tools-function-call-event, tools-no-server-execution.

    Two calls in one LLM answer reach the client as ONE
    response.function_call_arguments.done whose items keep the model's order and
    carry call_id, name and the arguments as a JSON string.
    """
    await ws.session_create(tools=TOOLS)
    reminder_args = {"text": "明天带伞", "minutes": 30}
    script_router(fake_llm, {
        (1, 0): Reply(text="", tool_calls=[
            ToolCallSpec("set_emotion", {"emotion": "happy"}, call_id="call_fc_a"),
            ToolCallSpec("set_reminder", reminder_args, call_id="call_fc_b"),
        ]),
        (1, 1): Reply(text="好的，提醒设好了。"),
    })
    n, _ = await speak(ws)
    fc = await ws.wait_for(FC, after=n, timeout=60)
    r1 = rid(fc)
    assert isinstance(r1, str) and r1
    items = fc.data.get("items")
    assert isinstance(items, list) and len(items) == 2, fc.data
    for item in items:
        check_fc_item_shape(item)
    assert [i["name"] for i in items] == ["set_emotion", "set_reminder"]
    assert len({i["call_id"] for i in items}) == 2
    assert json.loads(items[0]["arguments"]) == {"emotion": "happy"}
    assert json.loads(items[1]["arguments"]) == reminder_args

    # The gateway does not run the tools itself: nothing moves without results.
    quiet = await ws.quiet(1.0)
    assert not [e for e in quiet if e.type in (FC, "response.done", "response.canceled")], [
        e.type for e in quiet
    ]
    assert not requests_for(fake_llm, 1, hop=1)

    await send_results(ws, [tool_item(items[0]["call_id"], "表情已切换"),
                            tool_item(items[1]["call_id"], "提醒已设置")])
    final = await ws.wait_for(
        "response.done", after=pos(ws, fc) + 1,
        where=lambda d: d.get("status") == "completed", timeout=60,
    )
    assert rid(final) != r1
    assert len([e for e in ws.events[n:] if e.type == FC]) == 1


async def test_tool_hop_event_order_and_response_ids(ws, fake_llm):
    """tools-hop-ordering, tools-no-server-execution.

    resp_A speaks its text and relays the function call event; only after the
    client's results does it end with response.done{status:tool_calls}, after
    its output_audio.done.  Whether the call is relayed before or after the
    hop's speech has played out is not frozen (PLAN §4.3: output_audio.done
    with a pending tool -> THINKING, so the call may come first).  The
    follow-up answer is a new response id that ends with response.done{completed}.
    """
    await ws.session_create(tools=TOOLS)
    pre_text = "好的，我看一下。"
    answer = "现在是下午三点。"
    script_router(fake_llm, {
        (1, 0): Reply(text=pre_text, tool_calls=[ToolCallSpec("get_time", {}, call_id="call_order_1")]),
        (1, 1): Reply(text=answer),
    })
    n, _ = await speak(ws)
    fc = await ws.wait_for(FC, after=n, timeout=60)
    i_fc = pos(ws, fc)
    r1 = rid(fc)
    assert isinstance(r1, str) and r1
    # The call comes before any terminal event of the turn.
    assert not [e for e in ws.events[n:i_fc] if e.type in TERMINAL], ws.types()[n:i_fc]

    # The hop waits for the client: no terminal event, no second call event,
    # no other response and no second LLM request.  (resp_A may still be
    # finishing its speech meanwhile.)
    quiet = await ws.quiet(1.0)
    assert not [e for e in quiet if e.type in (FC, *TERMINAL)], [e.type for e in quiet]
    assert not [e for e in response_scoped(quiet) if rid(e) != r1], [e.type for e in quiet]
    assert not requests_for(fake_llm, 1, hop=1)

    t_results = await send_results(ws, [tool_item(fc.data["items"][0]["call_id"], "下午三点")])
    done1 = await ws.wait_for(
        TERMINAL, after=i_fc + 1,
        where=lambda d: d.get("response_id") == r1, timeout=15,
    )
    assert done1.type == "response.done" and done1.data.get("status") == "tool_calls", done1.data
    assert done1.t >= t_results
    i_done1 = pos(ws, done1)

    # Everything resp_A said came before its response.done.
    hop1 = [e for e in ws.events[n:i_done1] if rid(e) == r1]
    hop1_types = [e.type for e in hop1]
    assert "response.output_text.delta" in hop1_types, hop1_types
    assert "response.output_audio.delta" in hop1_types, hop1_types
    text_done = [e for e in hop1 if e.type == "response.output_text.done"]
    assert len(text_done) == 1 and text_done[0].data.get("text", "").strip() == pre_text, hop1_types
    # response.done after output_audio.done (PLAN §4.6 #4), which ends resp_A's audio.
    audio_done = [pos(ws, e) for e in hop1 if e.type == "response.output_audio.done"]
    assert len(audio_done) == 1, hop1_types
    assert all(pos(ws, e) < audio_done[0] for e in hop1 if e.type == "response.output_audio.delta")
    assert [e for e in hop1 if e.type == FC] == [fc], hop1_types

    final = await ws.wait_for(("response.done", "response.canceled"), after=i_done1 + 1, timeout=60)
    assert final.type == "response.done" and final.data.get("status") == "completed", final.data
    r2 = rid(final)
    assert isinstance(r2, str) and r2 and r2 != r1
    hop2 = [e for e in ws.events[n:] if rid(e) == r2]
    assert all(pos(ws, e) > i_done1 for e in hop2)
    hop2_types = [e.type for e in hop2]
    assert FC not in hop2_types
    assert "response.output_audio.delta" in hop2_types
    done_text = [e for e in hop2 if e.type == "response.output_text.done"]
    assert len(done_text) == 1 and done_text[0].data.get("text", "").strip() == answer
    # Nothing more for the first response once it is done.
    assert not [e for e in ws.events[i_done1 + 1 :] if rid(e) == r1]
    # The follow-up LLM request was made only after the client answered.
    hop1_req = requests_for(fake_llm, 1, hop=1)
    assert hop1_req, "no follow-up LLM request"
    assert all(r.t >= t_results - 0.05 for r in hop1_req)


async def test_next_llm_request_carries_assistant_tool_calls_and_tool_results(ws, fake_llm):
    """context-tool-hop-messages, tools-convert (tools on every hop).

    The follow-up request ends with: user(transcript), assistant{content: the
    hop text, tool_calls:[{id, type:function, function:{name, arguments}}]},
    then one role=tool message per call with the client's result.
    """
    await ws.session_create(tools=TOOLS)
    pre_text = "好的，我帮你设个提醒。"
    args = {"text": "明天带伞", "minutes": 30}
    script_router(fake_llm, {
        (1, 0): Reply(text=pre_text, tool_calls=[ToolCallSpec("set_reminder", args, call_id="call_ctx_1")]),
        (1, 1): Reply(text="设好了。"),
    })
    n, transcript = await speak(ws)
    fc = await ws.wait_for(FC, after=n, timeout=60)
    call_id = fc.data["items"][0]["call_id"]
    await send_results(ws, [tool_item(call_id, "提醒已设置，30分钟后")])
    final = await ws.wait_for("response.done", after=pos(ws, fc) + 1,
                              where=lambda d: d.get("status") == "completed", timeout=60)
    assert final

    hop0 = requests_for(fake_llm, 1, hop=0)[-1]
    hop1 = requests_for(fake_llm, 1, hop=1)[-1]
    msgs = hop1.messages
    assert len(msgs) >= 3
    user, assistant, tool = msgs[-3:]
    assert user.get("role") == "user" and user.get("content") == transcript
    assert assistant.get("role") == "assistant"
    assert (assistant.get("content") or "").strip() == pre_text
    calls = assistant.get("tool_calls")
    assert isinstance(calls, list) and len(calls) == 1, assistant
    call = calls[0]
    assert isinstance(call.get("id"), str) and call["id"]
    assert call.get("type") == "function"
    assert call["function"]["name"] == "set_reminder"
    assert isinstance(call["function"]["arguments"], str)
    assert json.loads(call["function"]["arguments"]) == args
    assert tool.get("role") == "tool"
    assert tool.get("tool_call_id") == call["id"]
    assert tool.get("content") == "提醒已设置，30分钟后"
    # Everything before the hop is the same conversation as the first request.
    assert msgs[: len(hop0.messages)] == hop0.messages
    # Tools are offered on every hop, not just the first request.
    assert hop1.body.get("tools") == hop0.body.get("tools")
    assert hop1.body.get("tools")
    assert hop1.body.get("tool_choice", "auto") == "auto"


async def test_tool_only_hop_has_empty_assistant_content(ws, fake_llm):
    """context-tool-hop-messages: a hop without text sends assistant content null/empty."""
    await ws.session_create(tools=TOOLS)
    script_router(fake_llm, {
        (1, 0): Reply(text="", tool_calls=[ToolCallSpec("get_time", {}, call_id="call_null_1")]),
        (1, 1): Reply(text="三点了。"),
    })
    n, _ = await speak(ws)
    fc = await ws.wait_for(FC, after=n, timeout=60)
    # No text or audio before the call: the hop produced none.
    assert not [e for e in ws.events[n : pos(ws, fc)]
                if e.type in ("response.output_text.delta", "response.output_audio.delta")]
    await send_results(ws, [tool_item(fc.data["items"][0]["call_id"], "15:00")])
    await ws.wait_for("response.done", after=pos(ws, fc) + 1,
                      where=lambda d: d.get("status") == "completed", timeout=60)
    hop1 = requests_for(fake_llm, 1, hop=1)[-1]
    _, assistant = last_assistant_with_calls(hop1)
    assert assistant.get("content") in (None, ""), assistant
    call = assistant["tool_calls"][0]
    assert call["function"]["name"] == "get_time"
    assert json.loads(call["function"]["arguments"]) == {}
    assert tool_messages(hop1)[call["id"]].get("content") == "15:00"


# ---------------------------------------------------------------------------
# Tool results from the client
# ---------------------------------------------------------------------------


async def test_tool_result_content_forms(ws, fake_llm):
    """tools-result-format: content parts are concatenated, a string is accepted,
    and an empty result still reaches the LLM as non-empty content."""
    await ws.session_create(tools=TOOLS)
    script_router(fake_llm, {
        (1, 0): Reply(text="", tool_calls=[
            ToolCallSpec("get_time", {}, call_id="call_form_a"),
            ToolCallSpec("set_emotion", {"emotion": "sad"}, call_id="call_form_b"),
            ToolCallSpec("set_reminder", {"text": "喝水", "minutes": 5}, call_id="call_form_c"),
        ]),
        (1, 1): Reply(text="好的。"),
    })
    n, _ = await speak(ws)
    fc = await ws.wait_for(FC, after=n, timeout=60)
    ids = {i["name"]: i["call_id"] for i in fc.data["items"]}
    assert set(ids) == {"get_time", "set_emotion", "set_reminder"}
    await send_results(ws, [
        tool_item(ids["get_time"], [
            {"type": "input_text", "text": "北京明天"},
            {"type": "input_text", "text": "晴，25度"},
        ]),
        {"type": "message", "role": "tool", "call_id": ids["set_emotion"], "content": "已切换"},
        tool_item(ids["set_reminder"], [{"type": "input_text", "text": ""}]),
    ])
    final = await ws.wait_for("response.done", after=pos(ws, fc) + 1,
                              where=lambda d: d.get("status") == "completed", timeout=60)
    assert final
    hop1 = requests_for(fake_llm, 1, hop=1)[-1]
    _, assistant = last_assistant_with_calls(hop1)
    upstream = {name: c["id"] for name, c in calls_by_name(assistant).items()}
    results = tool_messages(hop1)
    assert results[upstream["get_time"]]["content"] == "北京明天晴，25度"
    assert results[upstream["set_emotion"]]["content"] == "已切换"
    empty = results[upstream["set_reminder"]]["content"]
    assert isinstance(empty, str) and empty.strip(), "empty tool result must not reach the LLM empty"


async def test_hop_waits_for_every_call_and_ignores_unknown_call_ids(ws, fake_llm):
    """tools-result-format: results may arrive in separate events; unknown
    call_ids are ignored; the hop continues once every call is answered."""
    await ws.session_create(tools=TOOLS)
    script_router(fake_llm, {
        (1, 0): Reply(text="", tool_calls=[
            ToolCallSpec("get_time", {}, call_id="call_wait_a"),
            ToolCallSpec("set_emotion", {"emotion": "happy"}, call_id="call_wait_b"),
        ]),
        (1, 1): Reply(text="好的。"),
    })
    n, _ = await speak(ws)
    fc = await ws.wait_for(FC, after=n, timeout=60)
    r1 = rid(fc)
    ids = {i["name"]: i["call_id"] for i in fc.data["items"]}

    await send_results(ws, [tool_item("call_not_pending", "无关结果"),
                            tool_item(ids["get_time"], "十点")])
    quiet = await ws.quiet(1.5)
    assert not response_scoped(quiet), [e.type for e in quiet]
    assert not requests_for(fake_llm, 1, hop=1)

    await send_results(ws, [tool_item(ids["set_emotion"], "完成")])
    done1 = await ws.wait_for(("response.done", "response.canceled"), after=pos(ws, fc) + 1,
                              where=lambda d: d.get("response_id") == r1, timeout=15)
    assert done1.type == "response.done" and done1.data.get("status") == "tool_calls"
    await ws.wait_for("response.done", after=pos(ws, done1) + 1,
                      where=lambda d: d.get("status") == "completed", timeout=60)
    hop1 = requests_for(fake_llm, 1, hop=1)[-1]
    _, assistant = last_assistant_with_calls(hop1)
    upstream = {name: c["id"] for name, c in calls_by_name(assistant).items()}
    results = tool_messages(hop1)
    assert results[upstream["get_time"]]["content"] == "十点"
    assert results[upstream["set_emotion"]]["content"] == "完成"
    assert "call_not_pending" not in results
    assert "无关结果" not in json.dumps(hop1.messages, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Calls the session did not declare
# ---------------------------------------------------------------------------


async def test_only_unavailable_tool_calls_continue_without_client(ws, fake_llm):
    """tools-unavailable-all: calls to undeclared or filtered tools (ask_expert)
    are not sent to the client; the turn moves on to the next hop by itself and
    the LLM gets a tool message for each of those calls."""
    await ws.session_create(tools=TOOLS)
    script_router(fake_llm, {
        (1, 0): Reply(text="", tool_calls=[
            ToolCallSpec("ask_expert", {"question": "天气"}, call_id="call_un_a"),
            ToolCallSpec("web_search", {"q": "北京天气"}, call_id="call_un_b"),
        ]),
        (1, 1): Reply(text="明天北京晴。"),
    })
    n, _ = await speak(ws)
    final = await ws.wait_for("response.done", after=n,
                              where=lambda d: d.get("status") == "completed", timeout=60)
    turn = ws.events[n : pos(ws, final) + 1]
    assert FC not in [e.type for e in turn]
    dones = [e for e in turn if e.type == "response.done"]
    assert [d.data.get("status") for d in dones] == ["tool_calls", "completed"], [d.data for d in dones]
    assert rid(dones[0]) != rid(dones[1])
    assert "response.output_audio.delta" in [e.type for e in turn if rid(e) == rid(final)]

    hop1 = requests_for(fake_llm, 1, hop=1)[-1]
    _, assistant = last_assistant_with_calls(hop1)
    results = tool_messages(hop1)
    for call in assistant["tool_calls"]:
        content = results.get(call["id"], {}).get("content")
        assert isinstance(content, str) and content.strip(), (call, results)


async def test_mixed_hop_forwards_only_declared_calls(ws, fake_llm):
    """tools-unavailable-mixed: in a hop with a declared and an undeclared call,
    only the declared call reaches the client, and its result reaches the LLM.
    (What the LLM gets for the undeclared call is not frozen: see findings.)"""
    await ws.session_create(tools=TOOLS)
    script_router(fake_llm, {
        (1, 0): Reply(text="", tool_calls=[
            ToolCallSpec("web_search", {"q": "天气"}, call_id="call_mix_a"),
            ToolCallSpec("set_emotion", {"emotion": "happy"}, call_id="call_mix_b"),
        ]),
        (1, 1): Reply(text="好的。"),
    })
    n, _ = await speak(ws)
    fc = await ws.wait_for(FC, after=n, timeout=60)
    items = fc.data["items"]
    assert [i["name"] for i in items] == ["set_emotion"], items
    check_fc_item_shape(items[0])
    await send_results(ws, [tool_item(items[0]["call_id"], "已切换")])
    await ws.wait_for("response.done", after=pos(ws, fc) + 1,
                      where=lambda d: d.get("status") == "completed", timeout=60)
    hop1 = requests_for(fake_llm, 1, hop=1)[-1]
    _, assistant = last_assistant_with_calls(hop1)
    declared = calls_by_name(assistant)["set_emotion"]
    assert tool_messages(hop1)[declared["id"]]["content"] == "已切换"


# ---------------------------------------------------------------------------
# Hop limit
# ---------------------------------------------------------------------------


def offers_tools(req: RecordedRequest) -> bool:
    """The request lets the model call a tool (tools given, tool_choice not 'none')."""
    return bool(req.body.get("tools")) and req.body.get("tool_choice", "auto") != "none"


async def test_tool_loop_ends_within_four_llm_requests(ws, fake_llm):
    """tools-max-hops: a model that asks for a tool every time cannot keep the
    turn going forever.

    Every call the client gets is answered at once.  The turn must end within
    ~40 s with exactly one terminal event per response id, after at most 4 LLM
    requests.  The exact hop limit and how the turn closes are not frozen
    (Python: 3 requests, the third call is relayed, then response.canceled on
    a fresh id; the catalogue flags the silent end as a suspected bug).  A
    final spoken answer is allowed only from a request that offers no tools
    (no tools, or tool_choice "none"); the fake model answers such a request
    with text, and any request that offers tools with another get_time call.
    """
    await ws.session_create(tools=TOOLS)
    final_text = "现在是上午十点。"

    def route(req: RecordedRequest) -> Reply:
        if local_turn_index(fake_llm, req) == 1 and offers_tools(req):
            h = hop_of(req)
            return Reply(text="", tool_calls=[ToolCallSpec("get_time", {}, call_id=f"call_hop_{h}")])
        return Reply(text=final_text)

    fake_llm.script(*([route] * 24))
    n, _ = await speak(ws)

    # Answer every relayed call until the turn has settled: every response id
    # ended, the last terminal event came after the last LLM request, and 2 s
    # passed without any event.
    deadline = time.monotonic() + 40
    seen = n
    last_event_t = time.monotonic()
    fcs: list[Any] = []
    while True:
        assert time.monotonic() < deadline, f"turn did not end within 40 s; saw {ws.types()[n:]}"
        await asyncio.sleep(0.2)
        fresh = ws.events[seen:]
        seen += len(fresh)
        if fresh:
            last_event_t = time.monotonic()
        for ev in fresh:
            if ev.type == FC:
                fcs.append(ev)
                await send_results(ws, [tool_item(i["call_id"], "10:00") for i in ev.data["items"]])
        turn = ws.events[n:]
        started = {rid(e) for e in turn if e.type.startswith("response.") and rid(e)}
        ended = {rid(e) for e in turn if e.type in TERMINAL}
        reqs = requests_for(fake_llm, 1)
        last_req_t = max((r.t for r in reqs), default=float("inf"))
        last_end_t = max((e.t for e in turn if e.type in TERMINAL), default=float("-inf"))
        if (started and started <= ended and last_end_t > last_req_t
                and time.monotonic() - last_event_t >= 2.0):
            break

    turn = ws.events[n:]
    ended_ids = [rid(e) for e in turn if e.type in TERMINAL]
    assert len(ended_ids) == len(set(ended_ids)), f"a response id ended twice: {ended_ids}"
    # Nothing after the turn's last terminal event.
    i_last_end = max(i for i, e in enumerate(turn) if e.type in TERMINAL)
    assert not response_scoped(turn[i_last_end + 1 :]), [e.type for e in turn[i_last_end + 1 :]]

    reqs = requests_for(fake_llm, 1)
    hops = {hop_of(r) for r in reqs}
    # The first results were followed up; at most 4 LLM requests in the turn.
    assert {0, 1} <= hops and hops <= {0, 1, 2, 3}, hops
    assert len(fcs) <= 4, [e.data for e in fcs]

    # Spoken output only from one final answer to a request without tools.
    completed = [e for e in turn if e.type == "response.done" and e.data.get("status") == "completed"]
    assert len(completed) <= 1, [e.data for e in completed]
    spoken = {rid(e) for e in turn
              if e.type in ("response.output_text.delta", "response.output_audio.delta")}
    assert spoken <= {rid(e) for e in completed}, (spoken, [e.data for e in completed])
    if completed:
        tool_free = [r for r in reqs if not offers_tools(r)]
        assert tool_free, "a spoken final answer must come from a request that offers no tools"
        assert max(hop_of(r) for r in tool_free) == max(hops), "the tool-free request is the last one"
        final_rid = rid(completed[0])
        assert not [e for e in fcs if rid(e) == final_rid]
        text_done = [e for e in turn if e.type == "response.output_text.done" and rid(e) == final_rid]
        assert len(text_done) == 1 and text_done[0].data.get("text", "").strip() == final_text


# ---------------------------------------------------------------------------
# Cancel and tool hops
# ---------------------------------------------------------------------------


async def test_cancel_while_waiting_for_tool_results(ws, fake_llm):
    """cancel-during-tool-wait: response.cancel during the tool wait cancels the
    response; late results are ignored; the session keeps working.
    (The history the next request gets is not frozen: see findings.)"""
    await ws.session_create(tools=TOOLS)
    script_router(fake_llm, {
        (1, 0): Reply(text="", tool_calls=[ToolCallSpec("get_time", {}, call_id="call_cw_1")]),
        (1, 1): Reply(text="这个回答不应该出现。"),
        (2, 0): Reply(text="好的。"),
    })
    n, _ = await speak(ws)
    fc = await ws.wait_for(FC, after=n, timeout=60)
    r1 = rid(fc)
    t_cancel = await ws.send({"type": "response.cancel", "response_id": r1})
    canceled = await ws.wait_for(TERMINAL, after=pos(ws, fc) + 1,
                                 where=lambda d: d.get("response_id") == r1, timeout=5)
    assert canceled.type == "response.canceled", canceled.data
    assert canceled.t - t_cancel < CANCEL_BOUND_S, f"cancel took {canceled.t - t_cancel:.3f}s"

    # A result that arrives after the cancel does not resume the turn.
    await send_results(ws, [tool_item(fc.data["items"][0]["call_id"], "十点")])
    quiet = await ws.quiet(1.5)
    assert not response_scoped(quiet), [e.type for e in quiet]
    assert not requests_for(fake_llm, 1, hop=1)
    assert not [e for e in ws.events[n:] if e.type == "response.done" and rid(e) == r1]

    # The session still answers the next turn under a new response id.
    n2, transcript2 = await speak(ws, QUESTION)
    final = await ws.wait_done(after=n2, timeout=60)
    assert final.type == "response.done" and final.data.get("status") == "completed", final.data
    assert rid(final) != r1
    req2 = requests_for(fake_llm, 2, hop=0)[-1]
    assert req2.last_user_text() == transcript2


async def test_cancel_naming_previous_hop_is_ignored(ws, fake_llm):
    """cancel-tool-hop-fencing: after resp_A ends with done{tool_calls}, a cancel
    naming resp_A does not cancel the follow-up hop (a new response id)."""
    await ws.session_create(tools=TOOLS)
    script_router(fake_llm, {
        (1, 0): Reply(text="", tool_calls=[ToolCallSpec("set_emotion", {"emotion": "happy"},
                                                        call_id="call_fence_1")]),
        # Slow follow-up so the next hop is clearly in flight when the cancel lands.
        (1, 1): Reply(text="我现在很开心。", first_delay_s=2.0),
    })
    n, _ = await speak(ws)
    fc = await ws.wait_for(FC, after=n, timeout=60)
    r1 = rid(fc)
    await send_results(ws, [tool_item(fc.data["items"][0]["call_id"], "已切换")])
    done1 = await ws.wait_for(("response.done", "response.canceled"), after=pos(ws, fc) + 1,
                              where=lambda d: d.get("response_id") == r1, timeout=15)
    assert done1.type == "response.done" and done1.data.get("status") == "tool_calls"
    t_cancel = await ws.send({"type": "response.cancel", "response_id": r1})

    final = await ws.wait_for(("response.done", "response.canceled"), after=pos(ws, done1) + 1,
                              timeout=60)
    assert final.type == "response.done" and final.data.get("status") == "completed", final.data
    r2 = rid(final)
    assert r2 != r1
    hop2 = [e for e in ws.events[n:] if rid(e) == r2]
    # The follow-up was still in flight when the stale cancel arrived.
    assert hop2[0].t > t_cancel
    assert "response.output_audio.delta" in [e.type for e in hop2]
    assert not [e for e in ws.events[n:] if e.type == "response.canceled"]


# ---------------------------------------------------------------------------
# Tool timeout (gateway restarted with a short ECHOBRIDGE_TOOL_TIMEOUT_S)
# ---------------------------------------------------------------------------


@pytest.mark.xdist_group("mixed")
async def test_unanswered_tool_call_is_never_executed_and_times_out(timeout_ws, fake_llm):
    """tools-no-server-execution, tools-timeout: a call nobody answers (even
    get_time) is not answered by the gateway; after ECHOBRIDGE_TOOL_TIMEOUT_S
    the response is canceled and no further LLM request is made."""
    ws = timeout_ws
    await ws.session_create(tools=TOOLS)
    script_router(fake_llm, {
        (1, 0): Reply(text="", tool_calls=[ToolCallSpec("get_time", {}, call_id="call_to_1")]),
        (1, 1): Reply(text="这个回答不应该出现。"),
    })
    n, _ = await speak(ws)
    fc = await ws.wait_for(FC, after=n, timeout=60)
    r1 = rid(fc)
    end = await ws.wait_for(("response.done", "response.canceled"), after=pos(ws, fc) + 1,
                            timeout=TOOL_TIMEOUT_S + 10)
    assert end.type == "response.canceled" and rid(end) == r1, end.data
    waited = end.t - fc.t
    assert TOOL_TIMEOUT_S - 0.5 <= waited <= TOOL_TIMEOUT_S + 3.0, waited
    quiet = await ws.quiet(1.5)
    assert not response_scoped(quiet), [e.type for e in quiet]
    assert not requests_for(fake_llm, 1, hop=1)
    assert len(requests_for(fake_llm, 1)) >= 1


@pytest.mark.xdist_group("mixed")
async def test_tool_timeout_cancels_partial_hop_and_keeps_history_valid(timeout_ws, fake_llm):
    """tools-timeout, tools-result-format (late results ignored).

    One of two calls answered: still response.canceled after the timeout, no
    response.done and no further hop; a late result is ignored; the next turn's
    request is a valid OpenAI history.  Either the timed-out hop is dropped
    (no assistant tool_calls for it) or it is kept whole, every call id with a
    non-empty tool message; no orphan tool_call ids either way.
    """
    ws = timeout_ws
    await ws.session_create(tools=TOOLS)
    script_router(fake_llm, {
        (1, 0): Reply(text="", tool_calls=[
            ToolCallSpec("get_time", {}, call_id="call_tp_a"),
            ToolCallSpec("set_emotion", {"emotion": "sad"}, call_id="call_tp_b"),
        ]),
        (1, 1): Reply(text="这个回答不应该出现。"),
        (2, 0): Reply(text="好的。"),
    })
    n, _ = await speak(ws)
    fc = await ws.wait_for(FC, after=n, timeout=60)
    r1 = rid(fc)
    ids = {i["name"]: i["call_id"] for i in fc.data["items"]}
    await send_results(ws, [tool_item(ids["set_emotion"], "已切换")])
    end = await ws.wait_for(("response.done", "response.canceled"), after=pos(ws, fc) + 1,
                            timeout=TOOL_TIMEOUT_S + 10)
    assert end.type == "response.canceled" and rid(end) == r1, end.data
    assert TOOL_TIMEOUT_S - 0.5 <= end.t - fc.t <= TOOL_TIMEOUT_S + 3.0

    await send_results(ws, [tool_item(ids["get_time"], "十点")])
    quiet = await ws.quiet(1.5)
    assert not response_scoped(quiet), [e.type for e in quiet]
    assert not requests_for(fake_llm, 1, hop=1)

    n2, transcript2 = await speak(ws, QUESTION)
    final = await ws.wait_done(after=n2, timeout=60)
    assert final.type == "response.done" and final.data.get("status") == "completed", final.data
    req2 = requests_for(fake_llm, 2, hop=0)[-1]
    assert req2.last_user_text() == transcript2
    msgs = req2.messages
    assert_tool_chain_valid(msgs)
    last_user = max(i for i, m in enumerate(msgs) if m.get("role") == "user")
    kept = [m for m in msgs[:last_user] if m.get("role") == "assistant" and m.get("tool_calls")]
    if kept:
        # Kept: the whole hop, both calls (each answered, checked above).
        names = sorted(c["function"]["name"] for m in kept for c in m["tool_calls"])
        assert names == ["get_time", "set_emotion"], json.dumps(kept, ensure_ascii=False)


# ---------------------------------------------------------------------------
# TTS failure in a tool hop (gateway restarted with a TTS worker that fails)
# ---------------------------------------------------------------------------


def tts_down_overrides(failing_tts) -> dict[str, str]:
    """The stub for the Python gateway, the test-only switch for the C++
    server (each target ignores the other key)."""
    return {"ECHOBRIDGE_TTS_URL": failing_tts.url, "ECHOBRIDGE_FAULT_INJECT": "tts_fail"}


@pytest_asyncio.fixture
async def tts_down_ws(start_gateway, failing_tts):
    """A client of a gateway whose TTS worker (conftest ``failing_tts``) fails
    every synthesis."""
    gw = start_gateway(tts_down_overrides(failing_tts))
    client = await Ws.connect(gw)
    yield client
    await client.close()


async def test_tts_failure_still_runs_the_tool_round_trip_then_fails(tts_down_ws, fake_llm, failing_tts, start_gateway):
    """response-tts-failure-with-tools: TTS fails on the text before a tool
    call.  The client still gets the full text (output_text.done) and the call
    event; the response waits for the client's results and then ends with
    response.done{status:failed, reason:tts_unavailable}.  No follow-up LLM
    request and no follow-up response.

    Whether output_text.done comes before or after the call event is not
    frozen (as in test_tool_hop_event_order_and_response_ids, the call may be
    relayed as soon as the LLM stream ends).
    """
    ws = tts_down_ws
    await ws.session_create(tools=TOOLS)
    pre_text = "好的，我帮你查一下现在几点。"
    script_router(fake_llm, {
        (1, 0): Reply(text=pre_text, tool_calls=[ToolCallSpec("get_time", {}, call_id="call_ttsfail_1")]),
        (1, 1): Reply(text="这个回答不应该出现。"),
    })
    synth_before = failing_tts.synth_requests
    n, _ = await speak(ws)
    first = await ws.wait_for((FC, *TERMINAL), after=n, timeout=60)
    r1 = rid(first)
    quiet: list[Any] = []
    t_results = None
    if first.type == FC:
        # The response waits for the client's results.
        quiet = await ws.quiet(1.0)
        t_results = await send_results(ws, [tool_item(first.data["items"][0]["call_id"], "下午三点")])
    end = await ws.wait_for(TERMINAL, after=n, where=lambda d: d.get("response_id") == r1, timeout=30)
    await ws.quiet(1.5)
    if (failing_tts.synth_requests == synth_before
            and start_gateway(tts_down_overrides(failing_tts)).fault_inject() != "tts_fail"):
        pytest.skip("TTS fault could not be injected via ECHOBRIDGE_TTS_URL or ECHOBRIDGE_FAULT_INJECT on this target")

    assert first.type == FC, f"the tool call was dropped: {ws.types()[n:]}"
    assert r1 and isinstance(r1, str)
    assert not [e for e in quiet if e.type in TERMINAL], [e.type for e in quiet]
    assert end.type == "response.done", end.data
    assert end.data.get("status") == "failed" and end.data.get("reason") == "tts_unavailable", end.data
    assert t_results is not None and end.t >= t_results

    i_end = pos(ws, end)
    turn = ws.events[n : i_end + 1]
    r1_events = [e for e in turn if rid(e) == r1]
    text_done = [e for e in r1_events if e.type == "response.output_text.done"]
    assert len(text_done) == 1, [e.type for e in r1_events]
    assert text_done[0].data.get("text", "").strip() == pre_text
    assert [e for e in r1_events if e.type == FC] == [first]
    # Exactly one response in the turn, and nothing after its done.
    assert {rid(e) for e in response_scoped(turn)} == {r1}, [e.data for e in response_scoped(turn)]
    assert not response_scoped(ws.events[i_end + 1 :]), [e.type for e in ws.events[i_end + 1 :]]
    # No follow-up hop: the LLM got no request after the tool results.
    assert not requests_for(fake_llm, 1, hop=1)
    assert all(r.t < t_results for r in requests_for(fake_llm, 1))
