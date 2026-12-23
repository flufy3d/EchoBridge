"""Phase 9 Stage 4: pre-emptive phrase + cloud continuation black-box tests (C++-only).

Contract: ``var/bench/phase9/phase4_interfaces.md`` §11 (21 tests, rev. 5) and
``var/bench/phase9/phase4_plan.md`` §8.6.

This suite exercises the phrase-on product path (``ECHOBRIDGE_PREEMPT=1``),
continuation note, dedup, dead-air attribution counters, cancel races, D7 load
failure (503), and the rejected-phrase fallback.  It skips on targets without
``workers.preempt`` (e.g. the Python gateway).

Tests are ordered by gateway override set so ``GatewayPool`` minimizes restarts.
"""

from __future__ import annotations

import asyncio
import math
import re
import struct
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import websockets

from .harness import (
    Event,
    FakeLLM,
    Gateway,
    RecordedRequest,
    Reply,
    ToolCallSpec,
    Ws,
    load_pcm16k,
    past_turn,
    response_events,
)
from .test_http import _parse_metrics
from .test_response import (
    ASR_COMPLETED,
    AUDIO_DELTA,
    AUDIO_DONE,
    AUDIO_STARTED,
    FRAME_BYTES,
    FRAME_S,
    GREETING,
    PACING_SLACK_S,
    RESPONSE_CANCELED,
    RESPONSE_DONE,
    TEXT_DELTA,
    TEXT_DONE,
    TOOL_CALLS,
    of,
    text_of,
)

QUESTION = "blackbox-audio/question.wav"  # "你好呀，今天过得怎么样？"
WEATHER = "blackbox-audio/weather.wav"  # "明天北京的天气怎么样？"
STOP_WAV = "blackbox-audio/stop_suffix.wav"  # "好了，不用讲了"

NOTE_RE = re.compile(r"（你已经说出了「(.*)」，请从这句话后面直接接着说，不要重复。）$", re.S)
INTERJECTIONS = set("嗯啊哦噢呃唔嘿哈呀诶欸哎唉")

PHRASE_OUTCOMES = ("spoken", "filtered", "timeout", "canceled", "error", "off")
DEDUP_OUTCOMES = ("hit", "short_drop", "miss", "no_text", "failed")
DEAD_AIR_CLASSES = ("wait_ok", "wait_retried", "gateway", "fail", "runaway")

P4_SERIES: tuple[str, ...] = tuple(
    [f'echobridge_preempt_phrases_total{{outcome="{o}"}}' for o in PHRASE_OUTCOMES]
    + [f'echobridge_preempt_dedup_total{{outcome="{o}"}}' for o in DEDUP_OUTCOMES]
    + [f'echobridge_dead_air_spans_total{{class="{c}"}}' for c in DEAD_AIR_CLASSES]
    + ["echobridge_llm_streams_total"]
)
CORE_SERIES = (
    "echobridge_up",
    "echobridge_uptime_seconds",
    "echobridge_rss_mb",
    "echobridge_active_session",
    "echobridge_info",
)

TOOLS = [
    {
        "type": "function",
        "name": "get_time",
        "description": "获取当前时间",
        "parameters": {"type": "object", "properties": {}},
    }
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def alnum_fold(text: str) -> str:
    return "".join(ch for ch in "".join(c.casefold() for c in text) if ch.isalnum())


def est_audio_s(phrase: str) -> float:
    """Plan §8.6 / contract §11: duration fit + 2*sd + first-frame bound."""
    return 0.51 + 0.199 * len(phrase) + 0.42 + 0.2


def continuation_note(phrase: str) -> str:
    return f"（你已经说出了「{phrase}」，请从这句话后面直接接着说，不要重复。）"


def oracle_phrase(last_user_text: str) -> str:
    m = NOTE_RE.search(last_user_text)
    return m.group(1) if m else ""


def strip_note(last_user_text: str) -> str:
    return NOTE_RE.sub("", last_user_text)


def assert_phrase_structural(phrase: str) -> str:
    """Assert S0-S3 structural validity (kPhraseMaxChars = 12)."""
    assert phrase, "expected non-empty phrase P"
    assert phrase.endswith("，"), f"phrase must end with '，': {phrase!r}"
    core = phrase[:-1]
    folded = alnum_fold(core)
    assert len(folded) >= 2, f"S1/S3 violated: {phrase!r}"
    assert len(core) <= 12, f"S2 violated: {phrase!r}"
    assert not all(c in INTERJECTIONS for c in folded), f"S3 interjection-only: {phrase!r}"
    return core


def assert_real_time(events: list[Event]) -> None:
    deltas = of(events, AUDIO_DELTA)
    if len(deltas) < 2:
        return
    t0 = deltas[0].t
    for i, ev in enumerate(deltas):
        ahead = i * FRAME_S - (ev.t - t0)
        assert ahead <= PACING_SLACK_S, f"frame {i} arrived {ahead:.3f}s ahead of real time (limit {PACING_SLACK_S}s)"


def flat_metrics(gw: Gateway) -> dict[str, float]:
    r = gw.get("/metrics", timeout=3.0)
    assert r.status_code == 200
    parsed = _parse_metrics(r.text)
    out: dict[str, float] = {}
    for name, samples in parsed.items():
        for labels, val in samples:
            out[name + labels] = val
    return out


def metrics_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    return {k: after.get(k, 0.0) - before.get(k, 0.0) for k in P4_SERIES}


def poll_metrics_until_phrase(gw: Gateway, before: dict[str, float], want_min_phrases: float = 1.0) -> dict[str, float]:
    """Contract §11: poll every 50 ms up to 2 s until sum(phrases deltas) >= want_min_phrases."""
    deadline = time.monotonic() + 2.0
    last = flat_metrics(gw)
    while True:
        delta = metrics_delta(before, last)
        total = sum(delta[f'echobridge_preempt_phrases_total{{outcome="{o}"}}'] for o in PHRASE_OUTCOMES)
        if total >= want_min_phrases or time.monotonic() >= deadline:
            return delta
        time.sleep(0.05)
        last = flat_metrics(gw)


def extract_preempt_line(log_slice: str, rid: str | None = None) -> str:
    lines = [ln for ln in log_slice.splitlines() if "preempt response=" in ln]
    if rid:
        lines = [ln for ln in lines if f"preempt response={rid} " in ln]
    assert len(lines) == 1, f"expected 1 preempt line (rid={rid}), got {len(lines)}: {lines}"
    return lines[0]


def parse_chunk0_frames(preempt_line: str) -> int:
    m = re.search(r"chunk_frames=([0-9]+)", preempt_line)
    assert m, f"no chunk_frames in preempt line: {preempt_line}"
    return int(m.group(1))


def unrelated_reply(phrase: str, base: str = "关于这件事情，我现在给你详细说明一下。") -> str:
    folded = alnum_fold(phrase)
    if folded and alnum_fold(base)[:1] == folded[:1]:
        return "其实这件事情，我现在给你详细说明一下。"
    return base


def chat_reqs(fake_llm: FakeLLM) -> list[RecordedRequest]:
    return [r for r in fake_llm.requests if r.is_chat]


async def run_voice_turn(
    ws: Ws,
    wav: str = QUESTION,
    timeout: float = 35.0,
) -> tuple[str, str, Event, list[Event], int]:
    """Send a voice utterance and wait for hop-0 terminal event."""
    pcm = load_pcm16k(wav)
    n0 = ws.index()
    await ws.say(pcm)
    comp = await ws.wait_for(ASR_COMPLETED, after=n0, timeout=20.0)
    ci = next(i for i in range(n0, len(ws.events)) if ws.events[i] is comp)
    end = await ws.wait_done(after=ci, timeout=timeout)
    rid = str(end.data.get("response_id", ""))
    evs = response_events(ws, rid)
    return str(comp.data.get("transcript", "")), rid, end, evs, ci


def make_short_blip_pcm() -> bytes:
    """First 780 ms of stop_tingyixia.wav (~120 ms speech < 250 ms min_speech_ms) -> transcription.failed."""
    return load_pcm16k("blackbox-audio/stop_tingyixia.wav")[: 780 * 32]


def require_cpp_preempt(gw: Gateway) -> dict[str, Any]:
    rz = gw.get("/readyz", timeout=3.0).json()
    if "preempt" not in (rz.get("workers") or {}):
        pytest.skip("target gateway has no workers.preempt (not Phase 4 C++ engine)")
    return rz


@pytest.fixture
def preempt_gw(start_gateway):
    gw = start_gateway({"ECHOBRIDGE_PREEMPT": "1"})
    require_cpp_preempt(gw)
    return gw


# ===========================================================================
# Group A: ECHOBRIDGE_PREEMPT=1 (15 tests sharing one gateway instance)
# ===========================================================================


def test_readyz_reports_preempt(preempt_gw):
    """#1: /readyz workers.preempt shape and 0 < vram_mb <= 1600 (covers 0.6B and 1.7B Q4_K_M)."""
    r = preempt_gw.get("/readyz", timeout=3.0)
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    p = body["workers"]["preempt"]
    assert p["ok"] is True
    assert p["state"] == "loaded"
    assert isinstance(p["model"], str) and p["model"]
    assert isinstance(p["vram_mb"], int) and 0 < p["vram_mb"] <= 1600, p


@pytest.mark.asyncio
async def test_custom_preempt_system_prompt(preempt_gw, fake_llm):
    """Client-supplied extension.preempt.system_prompt overrides the built-in neutral prompt."""
    custom_prompt = (
        "不管用户说什么，你都必须只输出固定四个字并以中文逗号结尾：小鲸鱼来，\n"
        "用户：明天天气怎么样？\n"
        "你：小鲸鱼来，\n"
        "用户：你好呀。\n"
        "你：小鲸鱼来，"
    )
    ws = await Ws.connect(preempt_gw)
    try:
        await ws.session_create(extension={"preempt": {"system_prompt": custom_prompt}})
        captured: dict[str, str] = {}

        def fn(req: RecordedRequest) -> Reply:
            p = oracle_phrase(req.last_user_text())
            captured["p"] = p
            assert_phrase_structural(p)
            return Reply(text="我现在就帮你看看。")

        fake_llm.respond(fn)
        _, _, end, evs, _ = await run_voice_turn(ws, WEATHER)
        assert end.data.get("status") == "completed"
        assert captured.get("p") == "小鲸鱼来，", captured
        assert of(evs, TEXT_DONE)[0].data["text"].startswith("小鲸鱼来，")
    finally:
        await ws.close()


@pytest.mark.asyncio
@pytest.mark.slow
async def test_dedup_exact_and_variants(preempt_gw, fake_llm):
    """#4: exact repeat + punctuation/whitespace variants + 1-cp chunks -> dedup{hit}."""
    rest = "明天北京晴转多云。"
    variants: list[tuple[str, bool]] = [
        ("，", False),
        ("！", False),
        ("。", False),
        (" ", False),
        ("\n", False),
        ("", False),
        ("，", True),  # 1-code-point chunks
    ]
    ws = await Ws.connect(preempt_gw)
    try:
        await ws.session_create()
        for sep, single_cp in variants:
            captured: dict[str, str] = {}

            def fn(req: RecordedRequest, _sep: str = sep, _single: bool = single_cp) -> Reply:
                p = oracle_phrase(req.last_user_text())
                captured["p"] = p
                core = assert_phrase_structural(p)
                full = core + _sep + rest
                return Reply(text=full, chunks=list(full) if _single else None)

            fake_llm.respond(fn)
            m0 = flat_metrics(preempt_gw)
            _, rid, end, evs, _ = await run_voice_turn(ws, QUESTION)
            assert end.data.get("status") == "completed"
            p = captured["p"]
            td = of(evs, TEXT_DONE)
            assert len(td) == 1 and td[0].data["text"] == p + rest, (sep, single_cp, td)
            assert text_of(evs) == p + rest
            delta = poll_metrics_until_phrase(preempt_gw, m0)
            assert delta['echobridge_preempt_phrases_total{outcome="spoken"}'] == 1.0
            assert delta['echobridge_preempt_dedup_total{outcome="hit"}'] == 1.0
            assert delta["echobridge_llm_streams_total"] == 1.0
    finally:
        await ws.close()


@pytest.mark.asyncio
@pytest.mark.slow
async def test_dedup_miss_and_short(preempt_gw, fake_llm):
    """#5: partial repeat -> miss; prefix of core(P) -> short_drop; unrelated -> miss."""
    ws = await Ws.connect(preempt_gw)
    try:
        await ws.session_create()

        # (a) partial repeat -> miss
        cap: dict[str, str] = {}

        def fn_partial(req: RecordedRequest) -> Reply:
            p = oracle_phrase(req.last_user_text())
            core = assert_phrase_structural(p)
            rep = core[:-1] + "，然后我再仔细说。"
            cap["p"], cap["rep"] = p, rep
            return Reply(text=rep)

        fake_llm.respond(fn_partial)
        m0 = flat_metrics(preempt_gw)
        _, _, end, evs, _ = await run_voice_turn(ws, QUESTION)
        assert end.data.get("status") == "completed"
        assert of(evs, TEXT_DONE)[0].data["text"] == cap["p"] + cap["rep"]
        delta = poll_metrics_until_phrase(preempt_gw, m0)
        assert delta['echobridge_preempt_dedup_total{outcome="miss"}'] == 1.0

        # (b) shorter prefix of core(P) -> short_drop, completed, text.done == P
        def fn_short(req: RecordedRequest) -> Reply:
            p = oracle_phrase(req.last_user_text())
            core = assert_phrase_structural(p)
            cap["p"] = p
            return Reply(text=core[:-1])

        fake_llm.respond(fn_short)
        m0 = flat_metrics(preempt_gw)
        _, _, end, evs, _ = await run_voice_turn(ws, WEATHER)
        assert end.data.get("status") == "completed"
        assert of(evs, TEXT_DONE)[0].data["text"] == cap["p"]
        delta = poll_metrics_until_phrase(preempt_gw, m0)
        assert delta['echobridge_preempt_dedup_total{outcome="short_drop"}'] == 1.0

        # (c) unrelated reply -> miss
        def fn_unrelated(req: RecordedRequest) -> Reply:
            p = oracle_phrase(req.last_user_text())
            assert_phrase_structural(p)
            rep = unrelated_reply(p, "今天温度大约二十度。")
            cap["p"], cap["rep"] = p, rep
            return Reply(text=rep)

        fake_llm.respond(fn_unrelated)
        m0 = flat_metrics(preempt_gw)
        _, _, end, evs, _ = await run_voice_turn(ws, QUESTION)
        assert end.data.get("status") == "completed"
        assert of(evs, TEXT_DONE)[0].data["text"] == cap["p"] + cap["rep"]
        delta = poll_metrics_until_phrase(preempt_gw, m0)
        assert delta['echobridge_preempt_dedup_total{outcome="miss"}'] == 1.0
    finally:
        await ws.close()


@pytest.mark.asyncio
async def test_empty_cloud_after_phrase(preempt_gw, fake_llm):
    """#6: empty cloud reply after P -> completed, text.done == P, history has assistant(P), dedup{no_text}."""
    ws = await Ws.connect(preempt_gw)
    try:
        await ws.session_create()
        cap: dict[str, Any] = {}

        def fn1(req: RecordedRequest) -> Reply:
            cap["p1"] = oracle_phrase(req.last_user_text())
            assert_phrase_structural(cap["p1"])
            return Reply(text="")

        fake_llm.respond(fn1)
        m0 = flat_metrics(preempt_gw)
        t1, _, end1, evs1, _ = await run_voice_turn(ws, QUESTION)
        assert end1.data.get("status") == "completed"
        assert of(evs1, TEXT_DONE)[0].data["text"] == cap["p1"]
        delta = poll_metrics_until_phrase(preempt_gw, m0)
        assert delta['echobridge_preempt_phrases_total{outcome="spoken"}'] == 1.0
        assert delta['echobridge_preempt_dedup_total{outcome="no_text"}'] == 1.0

        # Turn 2 checks history holds assistant(P1)
        def fn2(req: RecordedRequest) -> Reply:
            cap["msgs2"] = req.messages
            return Reply(text="第二轮回复。")

        fake_llm.respond(fn2)
        await run_voice_turn(ws, WEATHER)
        msgs = cap["msgs2"]
        assert msgs[1] == {"role": "user", "content": t1}
        assert msgs[2] == {"role": "assistant", "content": cap["p1"]}
    finally:
        await ws.close()


@pytest.mark.asyncio
@pytest.mark.slow
async def test_llm_failure_after_phrase(preempt_gw, fake_llm):
    """#7: 500 x3 -> failed/llm_error, deltas == P, no text.done, history has assistant(P), dead_air{fail} +1, dedup{failed} +1."""
    ws = await Ws.connect(preempt_gw)
    try:
        await ws.session_create()
        cap: dict[str, Any] = {}
        fake_llm.script(Reply(status=500), Reply(status=500), Reply(status=500))
        m0 = flat_metrics(preempt_gw)
        t1, _, end1, evs1, _ = await run_voice_turn(ws, QUESTION)
        assert end1.data.get("status") == "failed"
        assert end1.data.get("reason") == "llm_error"
        chats1 = chat_reqs(fake_llm)
        assert len(chats1) == 3
        p1 = oracle_phrase(chats1[0].last_user_text())
        assert_phrase_structural(p1)
        assert text_of(evs1) == p1
        assert not of(evs1, TEXT_DONE), "failed turn must not emit output_text.done"
        delta = poll_metrics_until_phrase(preempt_gw, m0)
        assert delta['echobridge_preempt_phrases_total{outcome="spoken"}'] == 1.0
        assert delta['echobridge_preempt_dedup_total{outcome="failed"}'] == 1.0
        assert delta['echobridge_dead_air_spans_total{class="fail"}'] == 1.0

        # Turn 2: the failed turn left the user message and the phrase that was spoken
        def fn2(req: RecordedRequest) -> Reply:
            cap["msgs2"] = req.messages
            return Reply(text="恢复正常了。")

        fake_llm.respond(fn2)
        await run_voice_turn(ws, WEATHER)
        assert cap["msgs2"][1:-1] == past_turn(t1, p1), cap["msgs2"]
    finally:
        await ws.close()


@pytest.mark.asyncio
@pytest.mark.slow
async def test_slow_cloud_inserts_nothing(preempt_gw, fake_llm):
    """#8: slow cloud (delay = max(3.0, est_audio_s(P) + 1.5)) -> no filler, real-time, dead_air{wait_ok} +1."""
    ws = await Ws.connect(preempt_gw)
    try:
        await ws.session_create()
        cap: dict[str, Any] = {}

        def fn(req: RecordedRequest) -> Reply:
            p = oracle_phrase(req.last_user_text())
            assert_phrase_structural(p)
            rep = unrelated_reply(p, "明天北京是晴天，适合出门。")
            delay = max(3.0, est_audio_s(p) + 1.5)
            cap["p"], cap["rep"], cap["delay"] = p, rep, delay
            return Reply(text=rep, first_delay_s=delay)

        fake_llm.respond(fn)
        m0 = flat_metrics(preempt_gw)
        log_off = len(preempt_gw.log_text())
        _, rid, end, evs, _ = await run_voice_turn(ws, QUESTION)
        assert end.data.get("status") == "completed"
        p, rep = cap["p"], cap["rep"]
        deltas = [str(e.data["delta"]) for e in of(evs, TEXT_DELTA)]
        assert deltas[0] == p
        assert "".join(deltas[1:]) == rep
        assert of(evs, TEXT_DONE)[0].data["text"] == p + rep
        assert len(of(evs, AUDIO_STARTED)) == 1
        assert len(of(evs, AUDIO_DONE)) == 1
        assert_real_time(evs)
        delta = poll_metrics_until_phrase(preempt_gw, m0)
        assert delta['echobridge_dead_air_spans_total{class="wait_ok"}'] == 1.0, (cap, delta)
        # Precondition record: chunk_frames[0] present
        assert parse_chunk0_frames(extract_preempt_line(preempt_gw.log_text()[log_off:], rid)) >= 1
    finally:
        await ws.close()


@pytest.mark.asyncio
async def test_fast_cloud_has_no_dead_air(preempt_gw, fake_llm):
    """#9: immediate cloud reply -> text.done == P + dedup(reply), every dead_air counter unchanged."""
    ws = await Ws.connect(preempt_gw)
    try:
        await ws.session_create()
        cap: dict[str, str] = {}

        def fn(req: RecordedRequest) -> Reply:
            p = oracle_phrase(req.last_user_text())
            core = assert_phrase_structural(p)
            rest = "今天天气很好，阳光明媚。"
            cap["p"], cap["rest"] = p, rest
            return Reply(text=core + "，" + rest, first_delay_s=0.0, chunk_delay_s=0.005)

        fake_llm.respond(fn)
        m0 = flat_metrics(preempt_gw)
        _, _, end, evs, _ = await run_voice_turn(ws, QUESTION)
        assert end.data.get("status") == "completed"
        assert of(evs, TEXT_DONE)[0].data["text"] == cap["p"] + cap["rest"]
        delta = poll_metrics_until_phrase(preempt_gw, m0)
        for cls in DEAD_AIR_CLASSES:
            assert delta[f'echobridge_dead_air_spans_total{{class="{cls}"}}'] == 0.0, delta
    finally:
        await ws.close()


@pytest.mark.asyncio
@pytest.mark.slow
async def test_429_then_ok_keeps_the_note(preempt_gw, fake_llm):
    """#10: 429 then OK -> identical body, llm_streams +1, any dead_air increase is wait_retried only."""
    ws = await Ws.connect(preempt_gw)
    try:
        await ws.session_create()
        fake_llm.script(
            Reply(status=429),
            Reply(text="关于你问的问题，我来解答一下。"),
        )
        m0 = flat_metrics(preempt_gw)
        _, _, end, evs, _ = await run_voice_turn(ws, QUESTION)
        assert end.data.get("status") == "completed"
        chats = chat_reqs(fake_llm)
        assert len(chats) == 2
        assert chats[1].body == chats[0].body
        p = oracle_phrase(chats[0].last_user_text())
        assert_phrase_structural(p)
        assert of(evs, TEXT_DONE)[0].data["text"] == p + "关于你问的问题，我来解答一下。"
        delta = poll_metrics_until_phrase(preempt_gw, m0)
        assert delta["echobridge_llm_streams_total"] == 1.0
        for cls in DEAD_AIR_CLASSES:
            if cls != "wait_retried":
                assert delta[f'echobridge_dead_air_spans_total{{class="{cls}"}}'] == 0.0, delta
    finally:
        await ws.close()


@pytest.mark.asyncio
async def test_tool_hop_after_phrase(preempt_gw, fake_llm):
    """#11: hop-0 tool-only -> text.done == P, FC after audio.done, hop-1 has assistant(P)+tool and no note, llm_streams +2."""
    ws = await Ws.connect(preempt_gw)
    try:
        await ws.session_create(tools=TOOLS)
        cap: dict[str, Any] = {}
        hop1_reply = "现在是晚上八点整。"

        def fn(req: RecordedRequest) -> Reply:
            if any(m.get("role") == "tool" for m in req.messages):
                cap["hop1_msgs"] = req.messages
                return Reply(text=hop1_reply)
            cap["p"] = oracle_phrase(req.last_user_text())
            assert_phrase_structural(cap["p"])
            return Reply(text="", tool_calls=[ToolCallSpec(name="get_time", arguments={}, call_id="call_p4_11")])

        fake_llm.respond(fn)
        m0 = flat_metrics(preempt_gw)
        n0 = ws.index()
        await ws.say(load_pcm16k(QUESTION))
        comp = await ws.wait_for(ASR_COMPLETED, after=n0, timeout=20.0)
        ci = next(i for i in range(n0, len(ws.events)) if ws.events[i] is comp)
        fc = await ws.wait_for(TOOL_CALLS, after=ci, timeout=20.0)
        rid0 = str(fc.data["response_id"])
        # Reply with tool result
        await ws.send(
            {
                "type": "conversation.item.create",
                "event_id": "evt_tool_11",
                "items": [
                    {
                        "type": "message",
                        "role": "tool",
                        "call_id": "call_p4_11",
                        "content": [{"type": "input_text", "text": "20:00"}],
                    }
                ],
            }
        )
        # Wait for hop-0 tool_calls done and hop-1 completed done
        end0 = await ws.wait_done(after=ci, timeout=20.0)
        assert end0.data.get("status") == "tool_calls"
        e0_idx = next(i for i in range(ci, len(ws.events)) if ws.events[i] is end0)
        end1 = await ws.wait_done(after=e0_idx + 1, timeout=25.0)
        assert end1.data.get("status") == "completed"
        rid1 = str(end1.data["response_id"])
        assert rid1 != rid0

        evs0 = response_events(ws, rid0)
        evs1 = response_events(ws, rid1)
        p = cap["p"]
        assert of(evs0, TEXT_DONE)[0].data["text"] == p
        kinds0 = [e.type for e in evs0]
        assert kinds0.index(AUDIO_DONE) < kinds0.index(TOOL_CALLS)

        msgs1 = cap["hop1_msgs"]
        assert any(m.get("role") == "assistant" and m.get("content") == p and m.get("tool_calls") for m in msgs1), msgs1
        assert any(m.get("role") == "tool" and m.get("tool_call_id") == "call_p4_11" for m in msgs1), msgs1
        for m in msgs1:
            content = m.get("content") or ""
            if isinstance(content, str):
                assert not NOTE_RE.search(content), f"note leaked into hop 1: {m}"

        assert of(evs1, TEXT_DONE)[0].data["text"] == hop1_reply
        assert text_of(evs1) == hop1_reply

        delta = poll_metrics_until_phrase(preempt_gw, m0)
        assert delta['echobridge_preempt_phrases_total{outcome="spoken"}'] == 1.0
        assert delta["echobridge_llm_streams_total"] == 2.0
    finally:
        await ws.close()


@pytest.mark.asyncio
async def test_cancel_after_phrase_closes_upstream(preempt_gw, fake_llm):
    """#12: cancel after chat started and P delta arrived -> canceled < 300 ms, upstream aborted, dedup/dead_air unchanged."""
    ws = await Ws.connect(preempt_gw)
    try:
        await ws.session_create()
        fake_llm.respond(Reply(text="这条回答不应被发出。", first_delay_s=3.0))
        m0 = flat_metrics(preempt_gw)
        n0 = ws.index()
        await ws.say(load_pcm16k(QUESTION))
        comp = await ws.wait_for(ASR_COMPLETED, after=n0, timeout=20.0)
        ci = next(i for i in range(n0, len(ws.events)) if ws.events[i] is comp)
        reqs = await fake_llm.await_chat(1, timeout=15.0)
        req = reqs[-1]
        p = oracle_phrase(req.last_user_text())
        assert_phrase_structural(p)
        p_delta = await ws.wait_for(TEXT_DELTA, after=ci, timeout=10.0)
        assert p_delta.data["delta"] == p
        rid = str(p_delta.data["response_id"])

        t_cancel = time.monotonic()
        await ws.send({"type": "response.cancel"})
        can = await ws.wait_for(RESPONSE_CANCELED, after=ci, timeout=5.0)
        assert (can.t - t_cancel) < 0.3, f"cancel took {can.t - t_cancel:.3f}s"
        assert can.data.get("response_id") == rid

        # Wait for upstream abort and verify nothing arrives after canceled
        deadline = time.monotonic() + 3.0
        while not req.aborted and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert req.aborted, "upstream LLM stream was not aborted on cancel"
        await asyncio.sleep(0.5)
        can_idx = next(i for i in range(ci, len(ws.events)) if ws.events[i] is can)
        after_can = [e for e in ws.events[can_idx + 1 :] if e.data.get("response_id") == rid]
        assert not after_can, f"events arrived after canceled: {[e.type for e in after_can]}"

        delta = poll_metrics_until_phrase(preempt_gw, m0)
        assert delta['echobridge_preempt_phrases_total{outcome="spoken"}'] == 1.0
        for o in DEDUP_OUTCOMES:
            assert delta[f'echobridge_preempt_dedup_total{{outcome="{o}"}}'] == 0.0
        for cls in DEAD_AIR_CLASSES:
            assert delta[f'echobridge_dead_air_spans_total{{class="{cls}"}}'] == 0.0
    finally:
        await ws.close()


@pytest.mark.asyncio
async def test_cancel_near_generation(preempt_gw, fake_llm):
    """#13: response.cancel (and greeting commit) at completed -> 0 chats or 1 aborted, nothing after canceled, phrases += 1."""
    ws = await Ws.connect(preempt_gw)
    try:
        await ws.session_create()

        # Case 1: response.cancel immediately on completed
        fake_llm.respond(Reply(text="不应出现。", first_delay_s=2.0))
        m0 = flat_metrics(preempt_gw)
        chats_before = len(chat_reqs(fake_llm))
        n0 = ws.index()
        await ws.say(load_pcm16k(QUESTION))
        comp = await ws.wait_for(ASR_COMPLETED, after=n0, timeout=20.0)
        await ws.send({"type": "response.cancel"})
        ci = next(i for i in range(n0, len(ws.events)) if ws.events[i] is comp)
        can = await ws.wait_for(RESPONSE_CANCELED, after=ci, timeout=5.0)
        rid = str(can.data.get("response_id", ""))
        await asyncio.sleep(0.5)
        can_idx = next(i for i in range(ci, len(ws.events)) if ws.events[i] is can)
        after_can = [e for e in ws.events[can_idx + 1 :] if e.data.get("response_id") == rid]
        assert not after_can, f"events after canceled: {[e.type for e in after_can]}"
        new_chats = chat_reqs(fake_llm)[chats_before:]
        assert len(new_chats) <= 1
        if new_chats:
            deadline = time.monotonic() + 3.0
            while not new_chats[0].aborted and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            assert new_chats[0].aborted
        delta = poll_metrics_until_phrase(preempt_gw, m0)
        assert (
            delta['echobridge_preempt_phrases_total{outcome="canceled"}']
            + delta['echobridge_preempt_phrases_total{outcome="spoken"}']
            == 1.0
        ), delta

        # Case 2: greeting commit immediately on completed
        fake_llm.respond(Reply(text="不应出现二。", first_delay_s=2.0))
        m0 = flat_metrics(preempt_gw)
        chats_before = len(chat_reqs(fake_llm))
        n0 = ws.index()
        await ws.say(load_pcm16k(WEATHER))
        comp = await ws.wait_for(ASR_COMPLETED, after=n0, timeout=20.0)
        await ws.send({"type": "speech_text_buffer.append", "speech_id": "g13", "text": GREETING})
        await ws.send({"type": "speech_text_buffer.commit", "speech_id": "g13", "text": ""})
        ci = next(i for i in range(n0, len(ws.events)) if ws.events[i] is comp)
        can = await ws.wait_for(RESPONSE_CANCELED, after=ci, timeout=5.0)
        voice_rid = str(can.data.get("response_id", ""))
        can_idx = next(i for i in range(ci, len(ws.events)) if ws.events[i] is can)
        # Wait for greeting done
        greet_done = await ws.wait_for(RESPONSE_DONE, after=can_idx + 1, timeout=15.0)
        assert greet_done.data.get("response_id") != voice_rid
        after_can = [e for e in ws.events[can_idx + 1 :] if e.data.get("response_id") == voice_rid]
        assert not after_can, f"voice events after greeting supersede: {[e.type for e in after_can]}"
        new_chats = chat_reqs(fake_llm)[chats_before:]
        assert len(new_chats) <= 1
        if new_chats:
            deadline = time.monotonic() + 3.0
            while not new_chats[0].aborted and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            assert new_chats[0].aborted
        delta = poll_metrics_until_phrase(preempt_gw, m0)
        assert (
            delta['echobridge_preempt_phrases_total{outcome="canceled"}']
            + delta['echobridge_preempt_phrases_total{outcome="spoken"}']
            == 1.0
        ), delta
    finally:
        await ws.close()


@pytest.mark.asyncio
async def test_no_phrase_for_stop_or_short(preempt_gw, fake_llm):
    """#14: stop fixture -> done{stopped} only, 0 chats; short blip -> transcription.failed, 0 chats; counters unchanged."""
    ws = await Ws.connect(preempt_gw)
    try:
        await ws.session_create()
        m0 = flat_metrics(preempt_gw)
        chats0 = len(chat_reqs(fake_llm))

        # Stop phrase
        n0 = ws.index()
        await ws.say(load_pcm16k(STOP_WAV))
        end = await ws.wait_done(after=n0, timeout=20.0)
        assert end.data.get("status") == "stopped"
        rid = str(end.data.get("response_id", ""))
        evs = response_events(ws, rid)
        assert [e.type for e in evs] == [RESPONSE_DONE]
        assert len(chat_reqs(fake_llm)) == chats0

        # Short blip (< 250 ms)
        n1 = ws.index()
        await ws.say(make_short_blip_pcm(), tail_silence_ms=1500)
        fail = await ws.wait_for("conversation.item.input_audio_transcription.failed", after=n1, timeout=15.0)
        assert fail.type.endswith(".failed")
        await asyncio.sleep(0.3)
        assert len(chat_reqs(fake_llm)) == chats0

        m1 = flat_metrics(preempt_gw)
        delta = metrics_delta(m0, m1)
        for o in PHRASE_OUTCOMES:
            assert delta[f'echobridge_preempt_phrases_total{{outcome="{o}"}}'] == 0.0
        assert delta["echobridge_llm_streams_total"] == 0.0
    finally:
        await ws.close()


@pytest.mark.asyncio
async def test_greeting_has_no_phrase(preempt_gw, fake_llm):
    """#16: greeting commit -> audio only, no text events, 0 chats, counters unchanged."""
    ws = await Ws.connect(preempt_gw)
    try:
        await ws.session_create()
        m0 = flat_metrics(preempt_gw)
        chats0 = len(chat_reqs(fake_llm))
        n0 = ws.index()
        await ws.send({"type": "speech_text_buffer.append", "speech_id": "g16", "text": GREETING[:4]})
        await ws.send({"type": "speech_text_buffer.commit", "speech_id": "g16", "text": GREETING[4:]})
        end = await ws.wait_done(after=n0, timeout=15.0)
        assert end.data.get("status") == "completed"
        evs = response_events(ws, str(end.data["response_id"]))
        assert not of(evs, TEXT_DELTA)
        assert not of(evs, TEXT_DONE)
        assert len(of(evs, AUDIO_STARTED)) == 1
        assert len(of(evs, AUDIO_DONE)) == 1
        assert len(chat_reqs(fake_llm)) == chats0
        delta = metrics_delta(m0, flat_metrics(preempt_gw))
        for o in PHRASE_OUTCOMES:
            assert delta[f'echobridge_preempt_phrases_total{{outcome="{o}"}}'] == 0.0
        assert delta["echobridge_llm_streams_total"] == 0.0
    finally:
        await ws.close()


@pytest.mark.asyncio
@pytest.mark.slow
async def test_slow_dedup_hold_is_wait(preempt_gw, fake_llm):
    """#18: slow dedup hold longer than P's audio -> no leaked delta, text.done == P + rest, dead_air{wait_ok} +1."""
    ws = await Ws.connect(preempt_gw)
    try:
        await ws.session_create()
        cap: dict[str, Any] = {}
        rest = "这是去重等待后的真正回答。"

        def fn(req: RecordedRequest) -> Reply:
            p = oracle_phrase(req.last_user_text())
            core = assert_phrase_structural(p)
            hold_s = est_audio_s(p) + 1.0
            # Send all but the last code point of core 0.05 s apart, then pause until hold_s, then last cp + "，" + rest
            prefix = list(core[:-1])
            spent = 0.05 * max(0, len(prefix) - 1)
            pause = max(0.5, hold_s - spent)
            chunks: list[str | tuple[str, float]] = [(ch, 0.05) for ch in prefix[:-1]]
            chunks.append((prefix[-1], pause))
            chunks.append(core[-1] + "，" + rest)
            cap["p"], cap["rest"] = p, rest
            return Reply(text=core + "，" + rest, chunks=chunks, first_delay_s=0.0)

        fake_llm.respond(fn)
        m0 = flat_metrics(preempt_gw)
        log_off = len(preempt_gw.log_text())
        _, rid, end, evs, _ = await run_voice_turn(ws, QUESTION)
        assert end.data.get("status") == "completed"
        p = cap["p"]
        deltas = [str(e.data["delta"]) for e in of(evs, TEXT_DELTA)]
        assert deltas[0] == p
        assert "".join(deltas[1:]) == rest
        assert of(evs, TEXT_DONE)[0].data["text"] == p + rest
        delta = poll_metrics_until_phrase(preempt_gw, m0)
        assert delta['echobridge_preempt_dedup_total{outcome="hit"}'] == 1.0
        assert delta['echobridge_dead_air_spans_total{class="wait_ok"}'] == 1.0, delta
        assert parse_chunk0_frames(extract_preempt_line(preempt_gw.log_text()[log_off:], rid)) >= 1
    finally:
        await ws.close()


@pytest.mark.asyncio
async def test_phrase_leads_text_and_audio(preempt_gw, fake_llm):
    """#2: P leads text+audio, ordering, counters, F11 no-text logging rule."""
    ws = await Ws.connect(preempt_gw)
    try:
        await ws.session_create()
        cap: dict[str, str] = {}

        def fn(req: RecordedRequest) -> Reply:
            p = oracle_phrase(req.last_user_text())
            assert_phrase_structural(p)
            rep = unrelated_reply(p, "天气不错，很适合散步。")
            cap["p"], cap["rep"], cap["user"] = p, rep, req.last_user_text()
            return Reply(text=rep)

        fake_llm.respond(fn)
        m0 = flat_metrics(preempt_gw)
        log_off = len(preempt_gw.log_text())
        transcript, rid, end, evs, _ = await run_voice_turn(ws, QUESTION)
        assert end.data.get("status") == "completed"
        p, rep = cap["p"], cap["rep"]
        assert cap["user"] == transcript + continuation_note(p)
        deltas = [str(e.data["delta"]) for e in of(evs, TEXT_DELTA)]
        assert deltas[0] == p
        assert "".join(deltas) == p + rep
        assert of(evs, TEXT_DONE)[0].data["text"] == p + rep
        assert len(of(evs, AUDIO_STARTED)) == 1
        assert len(of(evs, AUDIO_DONE)) == 1
        kinds = [e.type for e in evs]
        assert kinds.index(TEXT_DELTA) < kinds.index(AUDIO_STARTED)
        assert kinds.index(AUDIO_DONE) < kinds.index(TEXT_DONE)
        assert kinds.index(TEXT_DONE) < kinds.index(RESPONSE_DONE)
        assert_real_time(evs)

        delta = poll_metrics_until_phrase(preempt_gw, m0)
        assert delta['echobridge_preempt_phrases_total{outcome="spoken"}'] == 1.0
        assert delta["echobridge_llm_streams_total"] == 1.0

        log_slice = preempt_gw.log_text()[log_off:]
        assert p not in log_slice, f"F11 violated: phrase leaked into server log"
        assert transcript not in log_slice, f"F11 violated: transcript leaked into server log"
        assert parse_chunk0_frames(extract_preempt_line(log_slice, rid)) >= 1
    finally:
        await ws.close()


# First after the preempt_gw tests: the last of them leaves a PREEMPT=0 gateway, which this one starts with.
@pytest.mark.asyncio
async def test_metrics_phase4_series(start_gateway, fake_llm):
    """#19: /metrics exports all 4 counter families from start under both PREEMPT=1 and PREEMPT=0."""
    # Off case first (reuses PREEMPT=0 from test_03)
    gw0 = start_gateway({"ECHOBRIDGE_PREEMPT": "0"})
    rz0 = gw0.get("/readyz", timeout=3.0).json()
    assert "preempt" not in (rz0.get("workers") or {}), rz0

    r0 = gw0.get("/metrics", timeout=3.0)
    assert r0.status_code == 200
    if "echobridge_preempt_phrases_total" not in r0.text:
        pytest.skip("target gateway does not export Phase 4 /metrics counters (not Phase 4 C++ engine)")
    assert r0.text.endswith("\n")
    for fam in (
        "echobridge_preempt_phrases_total",
        "echobridge_preempt_dedup_total",
        "echobridge_dead_air_spans_total",
        "echobridge_llm_streams_total",
    ):
        assert f"# TYPE {fam} counter" in r0.text
    parsed0 = _parse_metrics(r0.text)
    for core in CORE_SERIES:
        assert core in parsed0, f"missing core series {core}"
    m0 = flat_metrics(gw0)
    for s in P4_SERIES:
        assert s in m0, f"missing Phase 4 series {s}"

    ws0 = await Ws.connect(gw0)
    try:
        await ws0.session_create()
        fake_llm.respond(Reply(text="关闭抢跑的一轮测试。"))
        _, _, end0, _, _ = await run_voice_turn(ws0, QUESTION)
        assert end0.data.get("status") == "completed"
        delta0 = poll_metrics_until_phrase(gw0, m0)
        assert delta0['echobridge_preempt_phrases_total{outcome="off"}'] == 1.0
        assert delta0["echobridge_llm_streams_total"] == 1.0
        for o in DEDUP_OUTCOMES:
            assert delta0[f'echobridge_preempt_dedup_total{{outcome="{o}"}}'] == 0.0
    finally:
        await ws0.close()

    # On case: verify all 4 families start present at 0 on fresh PREEMPT=1 and are non-decreasing
    gw1 = start_gateway({"ECHOBRIDGE_PREEMPT": "1"})
    require_cpp_preempt(gw1)
    r1 = gw1.get("/metrics", timeout=3.0)
    assert r1.status_code == 200 and r1.text.endswith("\n")
    m1_start = flat_metrics(gw1)
    for s in P4_SERIES:
        assert s in m1_start and m1_start[s] == 0.0, (s, m1_start.get(s))
    ws1 = await Ws.connect(gw1)
    try:
        await ws1.session_create()
        fake_llm.respond(Reply(text="开启抢跑的一轮测试。"))
        await run_voice_turn(ws1, QUESTION)
        d1 = poll_metrics_until_phrase(gw1, m1_start)
        m1_after = flat_metrics(gw1)
        for s in P4_SERIES:
            assert m1_after[s] >= m1_start[s]
        assert d1['echobridge_preempt_phrases_total{outcome="spoken"}'] == 1.0
    finally:
        await ws1.close()


@pytest.mark.asyncio
async def test_speculative_llm_is_ignored(start_gateway, fake_llm):
    """#2: ECHOBRIDGE_LLM_SPECULATIVE=1 is ignored -> exactly 1 chat request."""
    gw_spec = start_gateway({"ECHOBRIDGE_PREEMPT": "1", "ECHOBRIDGE_LLM_SPECULATIVE": "1"})
    ws2 = await Ws.connect(gw_spec)
    try:
        await ws2.session_create()
        fake_llm.respond(Reply(text="收到，已经回复了。"))
        chats_before = len(chat_reqs(fake_llm))
        _, _, end2, _, _ = await run_voice_turn(ws2, WEATHER)
        assert end2.data.get("status") == "completed"
        chats_new = chat_reqs(fake_llm)[chats_before:]
        assert len(chats_new) == 1, f"expected 1 chat request with LLM_SPECULATIVE=1, got {len(chats_new)}"
    finally:
        await ws2.close()


# ===========================================================================
# Group B: Fault-injection overrides (#15, #17, #21)
# ===========================================================================


@pytest.mark.asyncio
async def test_no_phrase_for_empty_asr(start_gateway, fake_llm):
    """#15: FAULT_INJECT=asr_empty -> failed 'empty speech', 0 chats, no response events, counters unchanged."""
    gw = start_gateway({"ECHOBRIDGE_PREEMPT": "1", "ECHOBRIDGE_FAULT_INJECT": "asr_empty"})
    require_cpp_preempt(gw)
    assert gw.get("/healthz").json().get("fault_inject") == "asr_empty"
    ws = await Ws.connect(gw)
    try:
        await ws.session_create()
        m0 = flat_metrics(gw)
        chats0 = len(chat_reqs(fake_llm))
        n0 = ws.index()
        await ws.say(load_pcm16k(QUESTION))
        fail = await ws.wait_for("conversation.item.input_audio_transcription.failed", after=n0, timeout=20.0)
        assert "empty" in str(fail.data).lower()
        await asyncio.sleep(0.3)
        resp_evs = [e for e in ws.events[n0:] if e.type.startswith("response.")]
        assert not resp_evs, f"unexpected response events: {[e.type for e in resp_evs]}"
        assert len(chat_reqs(fake_llm)) == chats0
        delta = metrics_delta(m0, flat_metrics(gw))
        for o in PHRASE_OUTCOMES:
            assert delta[f'echobridge_preempt_phrases_total{{outcome="{o}"}}'] == 0.0
        assert delta["echobridge_llm_streams_total"] == 0.0
    finally:
        await ws.close()


@pytest.mark.asyncio
async def test_tts_failure_after_phrase_dedups_the_drain(start_gateway, fake_llm):
    """#17: FAULT_INJECT=tts_fail -> failed/tts_unavailable, text.done == P + rest, history assistant == P + rest."""
    gw = start_gateway({"ECHOBRIDGE_PREEMPT": "1", "ECHOBRIDGE_FAULT_INJECT": "tts_fail"})
    require_cpp_preempt(gw)
    assert gw.get("/healthz").json().get("fault_inject") == "tts_fail"
    ws = await Ws.connect(gw)
    try:
        await ws.session_create()
        cap: dict[str, Any] = {}
        rest = "这是播报失败但被去重保留的正文。"

        def fn1(req: RecordedRequest) -> Reply:
            p = oracle_phrase(req.last_user_text())
            core = assert_phrase_structural(p)
            cap["p"] = p
            return Reply(text=core + "，" + rest)

        fake_llm.respond(fn1)
        t1, _, end1, evs1, _ = await run_voice_turn(ws, QUESTION)
        assert end1.data.get("status") == "failed"
        assert end1.data.get("reason") == "tts_unavailable"
        expected = cap["p"] + rest
        assert of(evs1, TEXT_DONE)[0].data["text"] == expected

        def fn2(req: RecordedRequest) -> Reply:
            cap["msgs2"] = req.messages
            return Reply(text="第二轮。")

        fake_llm.respond(fn2)
        await run_voice_turn(ws, WEATHER)
        assert cap["msgs2"][1] == {"role": "user", "content": t1}
        assert cap["msgs2"][2] == {"role": "assistant", "content": expected}
    finally:
        await ws.close()


@pytest.mark.asyncio
async def test_rejected_phrase_falls_back(start_gateway, fake_llm):
    """#21: FAULT_INJECT=preempt_reject -> Phase 3 fallback (no note, no dedup), phrases{filtered} +1, preempt log check."""
    gw = start_gateway({"ECHOBRIDGE_PREEMPT": "1", "ECHOBRIDGE_FAULT_INJECT": "preempt_reject"})
    require_cpp_preempt(gw)
    hz = gw.get("/healthz").json()
    assert hz.get("fault_inject") == "preempt_reject", hz

    ws = await Ws.connect(gw)
    try:
        await ws.session_create()
        reply = "没有抢跑句时的直接回答。"
        fake_llm.respond(Reply(text=reply))
        m0 = flat_metrics(gw)
        log_off = len(gw.log_text())
        chats0 = len(chat_reqs(fake_llm))
        transcript, rid, end, evs, _ = await run_voice_turn(ws, QUESTION)
        assert end.data.get("status") == "completed"
        new_chats = chat_reqs(fake_llm)[chats0:]
        assert len(new_chats) == 1
        assert new_chats[0].last_user_text() == transcript
        assert not NOTE_RE.search(new_chats[0].last_user_text())
        deltas = [str(e.data["delta"]) for e in of(evs, TEXT_DELTA)]
        assert "".join(deltas) == reply
        assert reply.startswith(deltas[0])
        assert of(evs, TEXT_DONE)[0].data["text"] == reply

        delta = poll_metrics_until_phrase(gw, m0)
        assert delta['echobridge_preempt_phrases_total{outcome="filtered"}'] == 1.0
        assert delta["echobridge_llm_streams_total"] == 1.0
        for o in DEDUP_OUTCOMES:
            assert delta[f'echobridge_preempt_dedup_total{{outcome="{o}"}}'] == 0.0

        pre_line = extract_preempt_line(gw.log_text()[log_off:], rid)
        assert "outcome=filtered" in pre_line, pre_line
        assert "verdict=reject:S1" in pre_line, pre_line
        assert "dedup=none" in pre_line, pre_line
    finally:
        await ws.close()


# ===========================================================================
# Group C: PREEMPT=1 + PREEMPT=0 comparison (#3 and #19)
# ===========================================================================


@pytest.mark.asyncio
async def test_history_keeps_spoken_text_not_the_note(preempt_gw, start_gateway, fake_llm):
    """#3: turn-2 messages == [system, user(t1), assistant(text.done1), user(t2 + note(P2))]; system == phrase-off."""
    ws = await Ws.connect(preempt_gw)
    try:
        await ws.session_create()
        cap: dict[str, Any] = {}

        def fn1(req: RecordedRequest) -> Reply:
            p1 = oracle_phrase(req.last_user_text())
            assert_phrase_structural(p1)
            cap["sys1"] = req.messages[0]
            return Reply(text=unrelated_reply(p1, "第一轮完整回复。"))

        fake_llm.respond(fn1)
        t1, _, end1, evs1, _ = await run_voice_turn(ws, QUESTION)
        assert end1.data.get("status") == "completed"
        td1 = of(evs1, TEXT_DONE)[0].data["text"]

        def fn2(req: RecordedRequest) -> Reply:
            cap["msgs2"] = req.messages
            cap["p2"] = oracle_phrase(req.last_user_text())
            assert_phrase_structural(cap["p2"])
            return Reply(text="第二轮回复。")

        fake_llm.respond(fn2)
        t2, _, end2, _, _ = await run_voice_turn(ws, WEATHER)
        assert end2.data.get("status") == "completed"
        assert cap["msgs2"] == [
            cap["sys1"],
            {"role": "user", "content": t1},
            {"role": "assistant", "content": td1},
            {"role": "user", "content": t2 + continuation_note(cap["p2"])},
        ]
    finally:
        await ws.close()

    # Compare system message byte-identically against PREEMPT=0
    gw0 = start_gateway({"ECHOBRIDGE_PREEMPT": "0"})
    ws0 = await Ws.connect(gw0)
    try:
        await ws0.session_create()
        sys0_holder: dict[str, Any] = {}

        def fn0(req: RecordedRequest) -> Reply:
            sys0_holder["sys0"] = req.messages[0]
            return Reply(text="关闭抢跑的回复。")

        fake_llm.respond(fn0)
        _, _, end0, _, _ = await run_voice_turn(ws0, QUESTION)
        assert end0.data.get("status") == "completed"
        assert cap["sys1"] == sys0_holder["sys0"]
    finally:
        await ws0.close()


# ===========================================================================
# Group D: D7 load failure (#20, wait="healthz", closes pool after)
# ===========================================================================


@pytest.mark.asyncio
async def test_preempt_load_failure_is_not_ready(gateway_pool, start_gateway, tmp_path: Path):
    """#20 (D7): missing GGUF and corrupt non-GGUF -> /readyz 503, workers.preempt failed, WS upgrade 503."""
    bad_file = tmp_path / "not_a_gguf.gguf"
    bad_file.write_bytes(b"NOT_A_VALID_GGUF" * 64)  # 1 KiB non-GGUF

    cases = [
        ("/nonexistent/qwen3.gguf", "ECHOBRIDGE_PREEMPT_GGUF"),
        (str(bad_file), "Preempt::load failed"),
    ]
    for gguf_path, expected_err in cases:
        gw = start_gateway(
            {"ECHOBRIDGE_PREEMPT": "1", "ECHOBRIDGE_PREEMPT_GGUF": gguf_path},
            wait="healthz",
        )
        try:
            # Poll /readyz until workers.preempt.state is no longer "loading"
            deadline = time.monotonic() + 120.0
            last_r: httpx.Response | None = None
            body: dict[str, Any] = {}
            while time.monotonic() < deadline:
                last_r = gw.get("/readyz", timeout=3.0)
                body = last_r.json()
                workers = body.get("workers") or {}
                if "preempt" not in workers:
                    pytest.skip("target gateway has no workers.preempt (not Phase 4 C++ engine)")
                if workers["preempt"].get("state") != "loading":
                    break
                await asyncio.sleep(0.5)
            assert last_r is not None
            assert last_r.status_code == 503, (gguf_path, last_r.status_code, body)
            assert body.get("ok") is False
            workers = body["workers"]
            p = workers["preempt"]
            assert p["ok"] is False
            assert p["state"] == "failed"
            assert isinstance(p.get("load_error"), str)
            if expected_err == "Preempt::load failed":
                assert p["load_error"].startswith(expected_err), p
            else:
                assert expected_err in p["load_error"], p
            assert workers["asr"]["ok"] is True, workers["asr"]
            assert workers["tts"]["ok"] is True, workers["tts"]

            # WS upgrade must be refused with HTTP 503
            ws_status = None
            try:
                async with websockets.connect(
                    gw.ws_url,
                    additional_headers={"Authorization": f"Bearer {gw.token}", "X-Device-Id": "bb-d7"},
                    open_timeout=5.0,
                ):
                    pytest.fail("WS upgrade succeeded while gateway not ready")
            except websockets.exceptions.InvalidStatus as exc:
                ws_status = exc.response.status_code
            except Exception as exc:
                # Fallback for older websockets versions exposing status_code directly
                ws_status = getattr(exc, "status_code", None)
                if ws_status is None:
                    raise
            assert ws_status == 503, f"expected WS 503, got {ws_status}"
        finally:
            gateway_pool.close()
