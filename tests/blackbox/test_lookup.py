"""Black-box contract: the assistant's own voice in the microphone, and lookups the
user talks over.

* Self echo: a full-duplex microphone picks up the answer that is playing.  A
  transcript that repeats it is dropped: no transcription event, no cancel.
* ``extension.lookup.tools`` ({tool: filler}) marks tools that only look
  something up.  The gateway speaks the filler when the model calls one without a
  word.  When the user talks over the wait, the call goes on: its result is told
  once nobody speaks, or goes into the next turn's request.  Tap and stop
  phrases drop it.

``Loopback`` plays the server's own audio back into the microphone the way the
device does (measured on the X10A: about 0.55 s after the frame was sent).
"""

from __future__ import annotations

import array
import asyncio
import base64
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from .harness import Reply, ToolCallSpec, Ws, default_extension, default_session, load_pcm16k, silence
from .test_tools import assert_tool_chain_valid, send_results, tool_item

ROOT = Path(__file__).resolve().parents[2]

STARTED = "conversation.item.input_audio_transcription.started"
COMPLETED = "conversation.item.input_audio_transcription.completed"
FAILED = "conversation.item.input_audio_transcription.failed"
FC = "response.function_call_arguments.done"
AUDIO_DELTA = "response.output_audio.delta"
TEXT_DONE = "response.output_text.done"

FILLER = "我查一下哦。"
LOOKUP = {"web_search": FILLER}
NEWS = "停火协议今天签署"


def tool(name: str) -> dict[str, Any]:
    return {"type": "function", "name": name, "description": name,
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}


TOOLS = [tool("web_search"), tool("set_emotion")]
SEARCH = ToolCallSpec("web_search", {"query": "news"}, call_id="call_search")


class Loopback:
    """The device's microphone: silence, plus with ``echo`` the server's audio ``delay_s`` later."""

    def __init__(self, ws: Ws, *, echo: bool = False, delay_s: float = 0.4, gain: float = 0.5):
        self.ws, self.delay_s, self.gain = ws, delay_s, gain
        self.echo = echo
        self.speech = b""
        self._seen = 0
        self._queue: list[tuple[float, bytes]] = []
        self._task = asyncio.create_task(self._run())

    def _collect(self) -> None:
        for e in self.ws.events[self._seen :]:
            if e.type == AUDIO_DELTA:
                src = array.array("h", base64.b64decode(e.data["delta"]))  # 20 ms at 24 kHz
                out = array.array("h", (int(self.gain * (src[i * 3 // 2] + src[min(i * 3 // 2 + i % 2, 479)]) / 2)
                                        for i in range(320)))
                self._queue.append((e.t + self.delay_s, out.tobytes()))
        self._seen = len(self.ws.events)

    async def _run(self) -> None:
        start, i = time.monotonic(), 0
        while True:
            self._collect()
            frame = b"\0" * 640
            if self.speech:
                frame, self.speech = self.speech[:640].ljust(640, b"\0"), self.speech[640:]
                self._queue = [q for q in self._queue if q[0] > time.monotonic()]
            elif self._queue and self._queue[0][0] <= time.monotonic():
                pcm = self._queue.pop(0)[1]
                frame = pcm if self.echo else frame
            await self.ws.append_pcm(frame, realtime=False)
            i += 1
            await asyncio.sleep(max(0.0, start + i * 0.02 - time.monotonic()))

    async def say(self, name: str) -> None:
        self.speech += load_pcm16k(f"blackbox-audio/{name}.wav")
        while self.speech:
            await asyncio.sleep(0.02)

    async def stop(self) -> None:
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)


async def open_session(ws: Ws, lookup: dict[str, str] | None = LOOKUP) -> None:
    extension = default_extension()
    extension["audio"] = {"input": {"full_duplex": True}}
    if lookup is not None:
        extension["lookup"] = {"tools": lookup}
    body = default_session()
    body["tools"] = TOOLS
    await ws.send({"type": "session.create", "event_id": "bb_create", "session": body, "extension": extension})
    await ws.wait_for("session.created", timeout=20)


def of(ws: Ws, n: int, *types: str) -> list[Any]:
    return [e for e in ws.events[n:] if e.type in types]


def dump(req: Any) -> str:
    return "\n".join(str(m.get("content")) for m in req.messages)


async def interrupted_lookup(ws: Ws, mic: Loopback, fake_llm, *later: Reply) -> int:
    """Ask, let the lookup start, talk over the wait.  Returns the index before the second utterance."""
    fake_llm.script(Reply(text="", tool_calls=[SEARCH]), *later)
    n = ws.index()
    await mic.say("question")
    await ws.wait_for(FC, after=n, timeout=60)
    await asyncio.sleep(0.5)
    n = ws.index()
    await mic.say("weather")
    await ws.wait_for("response.canceled", after=n, timeout=20)
    return n


# ---------------------------------------------------------------------------
# Self echo
# ---------------------------------------------------------------------------


async def test_own_voice_does_not_cancel_the_lookup(ws, fake_llm):
    """The 2026-12-22 failure: "我查一下哦。" came back through the microphone,
    became a user turn and canceled the search it had announced."""
    await open_session(ws, lookup=None)
    fake_llm.script(Reply(text=FILLER, tool_calls=[SEARCH]), Reply(text="停火协议今天签署了。"))
    mic = Loopback(ws, echo=True)
    try:
        n = ws.index()
        await mic.say("question")
        fc = await ws.wait_for(FC, after=n, timeout=60)
        await asyncio.sleep(2.5)  # the echo ends and passes the 500 ms endpoint
        await send_results(ws, [tool_item(fc.data["items"][0]["call_id"], NEWS)])
        await ws.wait_for("response.done", after=n, timeout=60, where=lambda d: d.get("status") == "completed")
        await ws.quiet(1.5)
    finally:
        await mic.stop()
    assert [e.data["transcript"] for e in of(ws, n, COMPLETED)][1:] == []
    assert not of(ws, n, "response.canceled", FAILED)
    assert len(fake_llm.chat_requests()) == 2


async def test_greeting_echo_is_not_a_user_turn(ws, fake_llm):
    await open_session(ws)
    mic = Loopback(ws, echo=True)
    try:
        await ws.send({"type": "speech_text_buffer.commit", "text": "我一直在这里等你回来。"})
        await ws.wait_for("response.done", timeout=45)
        await ws.quiet(2.5)
    finally:
        await mic.stop()
    assert not of(ws, 0, COMPLETED, "response.canceled")
    assert not fake_llm.chat_requests()


@pytest.mark.slow
async def test_repeating_the_question_afterwards_is_a_user_turn(ws, fake_llm):
    """Same words as the answer, but spoken after it: that is the user."""
    await open_session(ws)
    fake_llm.script(Reply(text="晴天。"))
    mic = Loopback(ws)
    try:
        await ws.send({"type": "speech_text_buffer.commit", "text": "你是想问，明天北京的天气怎么样？"})
        await ws.wait_for("response.done", timeout=45)
        n = ws.index()
        await asyncio.sleep(0.3)
        await mic.say("weather")
        heard = await ws.wait_for(COMPLETED, after=n, timeout=30)
        assert "天气" in heard.data["transcript"]
        done = await ws.wait_done(after=n)
        assert done.data.get("status") == "completed"
    finally:
        await mic.stop()


# ---------------------------------------------------------------------------
# Fillers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("call, text, spoken", [
    (SEARCH, "", FILLER),
    (SEARCH, "我瞧瞧。", "我瞧瞧。"),
    (ToolCallSpec("set_emotion", {}, call_id="call_e"), "", None),
], ids=["silent-lookup", "model-spoke", "not-a-lookup"])
async def test_filler_is_spoken_for_a_silent_lookup_only(ws, fake_llm, call, text, spoken):
    await open_session(ws)
    fake_llm.script(Reply(text=text, tool_calls=[call]), Reply(text="好了。"))
    mic = Loopback(ws)
    try:
        n = ws.index()
        await mic.say("question")
        fc = await ws.wait_for(FC, after=n, timeout=60)
        said = [e.data["text"] for e in of(ws, n, TEXT_DONE)]
        assert said == ([spoken] if spoken else [])
        audio = [e for e in of(ws, n, AUDIO_DELTA) if e.data["response_id"] == fc.data["response_id"]]
        assert bool(audio) == bool(spoken)
        await send_results(ws, [tool_item(call.call_id, "好")])
        await ws.wait_for("response.done", after=n, timeout=60, where=lambda d: d.get("status") == "completed")
    finally:
        await mic.stop()


# ---------------------------------------------------------------------------
# Lookups the user talks over
# ---------------------------------------------------------------------------


async def test_interrupted_lookup_is_told_when_nobody_speaks(ws, fake_llm):
    await open_session(ws)
    mic = Loopback(ws)
    try:
        n = await interrupted_lookup(ws, mic, fake_llm, Reply(text="晴天。"), Reply(text="刚才问的，协议签了。"))
        await ws.wait_for("response.done", after=n, timeout=60)
        second = fake_llm.chat_requests()[1]
        assert "还在查" in dump(second)
        assert_tool_chain_valid(second.messages)

        m = ws.index()
        await send_results(ws, [tool_item("call_search", NEWS)])
        done = await ws.wait_for("response.done", after=m, timeout=30)
        assert done.data.get("status") == "completed"
        await ws.quiet(2.5)
    finally:
        await mic.stop()
    assert [e.data["text"] for e in of(ws, m, TEXT_DONE)] == ["刚才问的，协议签了。"]
    assert not of(ws, m, STARTED, COMPLETED, "response.canceled")
    reqs = fake_llm.chat_requests()
    assert len(reqs) == 3  # told once
    assert NEWS in dump(reqs[2]) and reqs[2].body.get("tool_choice") == "none"
    assert_tool_chain_valid(reqs[2].messages)


@pytest.mark.slow
async def test_result_during_the_next_question_goes_into_that_turn(ws, fake_llm):
    await open_session(ws)
    mic = Loopback(ws)
    try:
        n = await interrupted_lookup(ws, mic, fake_llm, Reply(text="晴天。"), Reply(text="协议签了。"))
        await ws.wait_for("response.done", after=n, timeout=60)
        m = ws.index()
        speaking = asyncio.create_task(mic.say("question"))
        await ws.wait_for(STARTED, after=m, timeout=10)
        await send_results(ws, [tool_item("call_search", NEWS)])
        await speaking
        await ws.wait_for("response.done", after=m, timeout=60)
        await ws.quiet(3.0)
    finally:
        await mic.stop()
    reqs = fake_llm.chat_requests()
    assert len(reqs) == 3, "used up by the turn, not told again"
    assert NEWS in dump(reqs[2]) and "你好" in reqs[2].last_user_text()
    assert_tool_chain_valid(reqs[2].messages)


@pytest.mark.slow
async def test_result_interrupted_before_it_was_told_goes_into_the_next_turn(ws, fake_llm):
    """The result has arrived, but the user speaks up before the answer does."""
    await open_session(ws)
    mic = Loopback(ws)
    slow = Reply(text="协议签了。", first_delay_s=15)
    fake_llm.script(Reply(text="", tool_calls=[SEARCH]), slow, Reply(text="晴天。"))
    try:
        n = ws.index()
        await mic.say("question")
        await ws.wait_for(FC, after=n, timeout=60)
        await send_results(ws, [tool_item("call_search", NEWS)])
        await ws.wait_for("response.done", after=n, timeout=30)
        n = ws.index()
        await mic.say("weather")
        await ws.wait_for("response.canceled", after=n, timeout=20)
        await ws.wait_for("response.done", after=n, timeout=60)
        await ws.quiet(3.0)
    finally:
        await mic.stop()
    reqs = fake_llm.chat_requests()
    assert len(reqs) == 3, "used up by the turn, not told again"
    assert NEWS in dump(reqs[2]) and "天气" in reqs[2].last_user_text()
    assert_tool_chain_valid(reqs[2].messages)


@pytest.mark.parametrize("how", ["tap", "stop_phrase", "not_a_lookup"])
@pytest.mark.slow
async def test_abandoned_lookup_is_not_told(ws, fake_llm, how):
    await open_session(ws, lookup={} if how == "not_a_lookup" else LOOKUP)
    mic = Loopback(ws)
    try:
        n = await interrupted_lookup(ws, mic, fake_llm, Reply(text="晴天。"))
        await ws.wait_for("response.done", after=n, timeout=60)
        if how == "tap":
            await ws.send({"type": "response.cancel", "reason": "tap"})
        elif how == "stop_phrase":
            await asyncio.sleep(1.0)
            for _ in range(4):
                # The stop fixtures sit near the VAD threshold: say it until it is heard, and wait each
                # time, as one utterance may come out as several segments.
                m = ws.index()
                await mic.say("stop_suffix")
                await ws.quiet(2.5)
                stopped = [e for e in of(ws, m, "response.done") if e.data.get("status") == "stopped"]
                if stopped:
                    break
            assert stopped
        m = ws.index()
        await send_results(ws, [tool_item("call_search", NEWS)])
        await ws.quiet(3.0)
    finally:
        await mic.stop()
    assert not [e.type for e in ws.events[m:] if e.type.startswith("response.")]
    assert len(fake_llm.chat_requests()) == 2


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_selftest_cases():
    server = os.environ.get("ECHOBRIDGE_BB_CMD", "").strip() or str(ROOT / "build/win/echobridge-server.exe")
    path = Path(os.path.expanduser(server))
    exe = path.with_name(path.name.replace("echobridge-server", "echobridge-gateway-tool"))
    if not exe.exists():
        pytest.skip(f"{exe} not built")
    r = subprocess.run([str(exe), "--selftest", str(ROOT / "tests/selftest/lookup_cases.json")],
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stdout + r.stderr
