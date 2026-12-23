"""Black-box contract: conversations are remembered across connections and
restarts (MemKernel).  Every other test runs with an empty, unsaved memory
(``ECHOBRIDGE_MEMKERNEL_EPHEMERAL=1`` in harness.py)."""

from __future__ import annotations

from pathlib import Path

from .harness import Reply, past_turn
from .test_context import DONE, HAOBA, open_session, pcm, run_turn, user_msg

STORE = "ECHOBRIDGE_MEMKERNEL_STORE_PATH"


async def one_turn(gw, fake_llm, reply: str) -> tuple[str, list]:
    """A connection with one turn: its transcript and the request's messages."""
    fake_llm.respond(Reply(text=reply))
    ws, _ = await open_session(gw)
    try:
        transcript, done, _ = await run_turn(ws, pcm(HAOBA))
        assert done.type == DONE and done.data.get("status") == "completed", done.data
    finally:
        await ws.close()
    return transcript, fake_llm.chat_requests()[-1].messages


async def test_memory_outlives_connection_and_process(start_gateway, gateway_pool, fake_llm, tmp_path):
    store = tmp_path / "memory.npz"
    overrides = {"ECHOBRIDGE_MEMKERNEL_EPHEMERAL": "0", "ECHOBRIDGE_MEMKERNEL_GPU": "1", STORE: str(store)}
    gw = start_gateway(overrides)
    assert gw.get("/readyz").json()["workers"]["memkernel"]["store_state"] == "created"
    u1, first = await one_turn(gw, fake_llm, "第一句。")
    assert first[1:] == [user_msg(u1)]
    u2, second = await one_turn(gw, fake_llm, "第二句。")
    assert second[1:] == [*past_turn(u1, "第一句。"), user_msg(u2)]

    gateway_pool.close()
    assert store.stat().st_size > 0
    gw = start_gateway(overrides)
    assert gw.get("/readyz").json()["workers"]["memkernel"]["store_state"] == "loaded"


async def test_other_tests_leave_no_memory(gateway, fake_llm):
    await one_turn(gateway, fake_llm, "第一句。")
    u2, second = await one_turn(gateway, fake_llm, "第二句。")
    assert second[1:] == [user_msg(u2)]
    assert not Path(gateway.env()[STORE]).exists()
