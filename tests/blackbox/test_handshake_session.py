"""Black-box contract: WebSocket handshake, the single-device slot, the session
lifecycle and transport-level behavior.

Only WebSocket/HTTP to the gateway and the fake LLM are used.  What is frozen
here is what clients rely on: the Android app (Bearer + X-Device-Id, 5 s
connect, 8 s to session.created, 1 s to session.closed), the browser probe and
bench tools (subprotocol token, ?device_id=), and the deploy scripts
(/healthz ``"active":null`` while idle).

Catalogue ids covered by an explicit skip (see ``test_skipped_ids``):
  * session-receive-loop-serialization: describes the Python gateway running
    the final ASR inline in its receive loop (listed under suspected_bugs);
    no client depends on later frames being held back, so it is not frozen.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import signal
import time
from typing import Any

import httpx
import pytest
import websockets
from websockets.exceptions import InvalidStatus

from .harness import (
    BB_TOKEN,
    MIXED_SETTINGS,
    MIXED_SETTINGS_2,
    PING_INTERVAL_S,
    PLAIN_HTTP,
    Event,
    Gateway,
    Reply,
    ToolCallSpec,
    Ws,
    assert_speech_like,
    check_envelope,
    default_session,
    load_pcm16k,
    silence,
)

QUESTION = "blackbox-audio/question.wav"
# session.updated is optional (docs/PLAN.md §4.3 "可不发"; the app ignores
# it).  If a target sends it, it follows session.created at once.
UPDATED_GRACE_S = 0.5
ASR_COMPLETED = "conversation.item.input_audio_transcription.completed"
GREETING = "你好呀，我在呢。今天也要开开心心的呀。"
LONG_GREETING = (
    "你好呀，我在呢。今天天气很好，我们可以一起聊聊天，"
    "说说今天发生的有趣的事情，好不好呀？我会一直在这里陪着你的。"
)
SET_EMOTION_TOOL = {
    "type": "function",
    "name": "set_emotion",
    "description": "改变表情",
    "parameters": {
        "type": "object",
        "properties": {"emotion": {"type": "string", "enum": ["happy", "sad"]}},
        "required": ["emotion"],
    },
}
ANDROID_EXTENSION = {
    "asr": {"extra": {}},
    "tts": {"extra": {}},
    "dialog": {"extra": {"enable_loudness_norm": True}},
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _open(
    gw: Gateway,
    *,
    path: str = "/echobridge/ws",
    query: str = "",
    headers: dict[str, str] | None = None,
    subprotocols: list[str] | None = None,
    bearer: str | None = BB_TOKEN,
    compression: str | None = "deflate",
) -> Ws:
    """Connect like a client would; ``bearer=None`` sends no Bearer header."""
    hdrs = dict(headers or {})
    if bearer is not None:
        hdrs["Authorization"] = f"Bearer {bearer}"
    return await Ws.connect(gw, auth="none", headers=hdrs, subprotocols=subprotocols,
                            path=path, query=query, compression=compression)


async def _status(gw: Gateway, **kw: Any) -> int:
    """HTTP status of the upgrade: 101 if accepted (then closed again)."""
    try:
        ws = await _open(gw, **kw)
    except InvalidStatus as exc:
        return exc.response.status_code
    await ws.close()
    return 101


async def _http(gw: Gateway, path: str, **kw: Any) -> httpx.Response:
    async with httpx.AsyncClient(timeout=10, **PLAIN_HTTP) as client:
        return await client.get(gw.base_url + path, **kw)


async def _active(gw: Gateway) -> dict[str, Any] | None:
    return (await _http(gw, "/healthz")).json().get("active")


async def _assert_slot_held(gw: Gateway) -> None:
    """/healthz ``active`` is a non-empty object while a session holds the
    slot.  Only null versus non-null is frozen (the deploy scripts read no
    more); the object's fields are not."""
    r = await _http(gw, "/healthz")
    active = r.json().get("active")
    assert isinstance(active, dict) and active, r.text
    assert '"active":null' not in r.text


async def _wait_released(gw: Gateway, timeout: float) -> float:
    """Poll /healthz until no session holds the slot; return the wait in s."""
    start = time.monotonic()
    while True:
        active = await _active(gw)
        if active is None:
            return time.monotonic() - start
        if time.monotonic() - start > timeout:
            raise AssertionError(f"slot still held after {timeout}s: {active}")
        await asyncio.sleep(0.1)


async def _closed(ws: Ws, timeout: float) -> None:
    await asyncio.wait_for(ws.closed.wait(), timeout)


async def _session_close(ws: Ws, timeout: float = 5.0) -> float:
    """session.close -> session.closed -> socket closed; returns the latency."""
    n = ws.index()
    t0 = await ws.send({"type": "session.close", "event_id": "bb_close"})
    closed = await ws.wait_for("session.closed", after=n, timeout=timeout)
    await _closed(ws, timeout)
    return closed.t - t0


async def _create(ws: Ws, **session_fields: Any) -> dict[str, Any]:
    """session.create; returns session.created (after the optional
    session.updated, if one follows at once)."""
    return await ws.session_create(**session_fields)


async def _wait_created(ws: Ws, *, after: int = 0, timeout: float = 10) -> tuple[Event, Event | None]:
    """session.created, then the optional session.updated if it arrives
    within ``UPDATED_GRACE_S``; also checks the optional event's contract."""
    created = await ws.wait_for("session.created", after=after, timeout=timeout)
    try:
        updated: Event | None = await ws.wait_for("session.updated", after=after, timeout=UPDATED_GRACE_S)
    except TimeoutError:
        updated = None
    _assert_updated_matches(ws, created, updated)
    return created, updated


def _assert_updated_matches(ws: Ws, created: Event, updated: Event | None) -> None:
    """If session.updated was sent: once, right after session.created, with
    the identical session object."""
    assert len(ws.of_type("session.updated")) == (0 if updated is None else 1), ws.types()
    if updated is None:
        return
    i = ws.events.index(created)
    assert ws.events[i + 1] == updated, ws.types()[: i + 3]
    assert updated.data.get("session") == created.data["session"]


def _create_event(session: Any = None, **session_fields: Any) -> dict[str, Any]:
    body = default_session() if session is None else session
    if isinstance(body, dict):
        body = {**body, **session_fields}
    return {"type": "session.create", "event_id": "bb_create", "session": body,
            "extension": ANDROID_EXTENSION}


def _greeting(text: str = GREETING, speech_id: str = "bb_greet") -> dict[str, Any]:
    return {"type": "speech_text_buffer.commit", "event_id": "bb_greet",
            "speech_id": speech_id, "text": text}


def _assert_protocol_error(data: dict[str, Any]) -> None:
    assert data["type"] == "error"
    err = data.get("error")
    assert isinstance(err, dict), data
    assert isinstance(err.get("message"), str) and err["message"], data
    assert err.get("code") == "protocol", data
    assert err.get("fatal") is True, data


def _metric(text: str, name: str) -> float:
    for line in text.splitlines():
        if line.startswith(name + " "):
            return float(line.split()[1])
    raise AssertionError(f"metric {name} missing")


async def _abort_quietly(ws: Ws) -> None:
    try:
        await ws.close()
    except Exception:
        pass


class RawWs:
    """Minimal RFC 6455 client: sends frames a library would refuse to send
    (invalid UTF-8) and decides itself whether to answer pings."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self.reader = reader
        self.writer = writer

    @classmethod
    async def connect(cls, gw: Gateway, headers: dict[str, str] | None = None) -> "RawWs":
        reader, writer = await asyncio.open_connection("127.0.0.1", gw.port)
        key = base64.b64encode(os.urandom(16)).decode()
        lines = [
            "GET /echobridge/ws HTTP/1.1",
            f"Host: 127.0.0.1:{gw.port}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}",
            "Sec-WebSocket-Version: 13",
            f"Authorization: Bearer {gw.token}",
        ] + [f"{k}: {v}" for k, v in (headers or {}).items()]
        writer.write(("\r\n".join(lines) + "\r\n\r\n").encode())
        await writer.drain()
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
        status = int(head.split(b" ", 2)[1])
        assert status == 101, head
        return cls(reader, writer)

    async def send_frame(self, opcode: int, payload: bytes = b"") -> None:
        mask = os.urandom(4)
        n = len(payload)
        if n < 126:
            header = bytes([0x80 | opcode, 0x80 | n])
        elif n < 65536:
            header = bytes([0x80 | opcode, 0x80 | 126]) + n.to_bytes(2, "big")
        else:
            header = bytes([0x80 | opcode, 0x80 | 127]) + n.to_bytes(8, "big")
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.writer.write(header + mask + masked)
        await self.writer.drain()

    async def send_json(self, event: dict[str, Any]) -> None:
        await self.send_frame(0x1, json.dumps(event, ensure_ascii=False).encode())

    async def recv_frame(self, timeout: float) -> tuple[int, bytes] | None:
        """(opcode, payload), or None once the server has closed TCP."""
        try:
            head = await asyncio.wait_for(self.reader.readexactly(2), timeout)
            n = head[1] & 0x7F
            if n == 126:
                n = int.from_bytes(await self.reader.readexactly(2), "big")
            elif n == 127:
                n = int.from_bytes(await self.reader.readexactly(8), "big")
            mask = await self.reader.readexactly(4) if head[1] & 0x80 else b""
            data = await self.reader.readexactly(n)
        except (asyncio.IncompleteReadError, ConnectionError):
            return None
        if mask:
            data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        return head[0] & 0x0F, data

    async def read_until(self, pred, timeout: float) -> list[tuple[int, bytes]]:
        frames: list[tuple[int, bytes]] = []
        deadline = time.monotonic() + timeout
        while True:
            frame = await self.recv_frame(max(0.05, deadline - time.monotonic()))
            if frame is None:
                return frames
            frames.append(frame)
            if pred(frame):
                return frames

    def close(self) -> None:
        try:
            self.writer.close()
        except Exception:
            pass


def _text_events(frames: list[tuple[int, bytes]]) -> list[dict[str, Any]]:
    return [json.loads(data) for op, data in frames if op == 0x1]


def _is_text_event(frame: tuple[int, bytes], type_: str) -> bool:
    return frame[0] == 0x1 and json.loads(frame[1]).get("type") == type_


async def _raw_create(raw: RawWs) -> list[tuple[int, bytes]]:
    """session.create over a RawWs; returns the frames up to session.created
    plus any that follow within ``UPDATED_GRACE_S`` (the optional
    session.updated).  Pings are not answered here."""
    await raw.send_json(_create_event())
    frames = await raw.read_until(lambda f: _is_text_event(f, "session.created"), 10)
    assert frames and _is_text_event(frames[-1], "session.created"), frames
    deadline = time.monotonic() + UPDATED_GRACE_S
    while (left := deadline - time.monotonic()) > 0:
        try:
            frame = await raw.recv_frame(left)
        except asyncio.TimeoutError:
            break
        if frame is None:
            break
        frames.append(frame)
        if _is_text_event(frame, "session.updated"):
            break
    return frames


def _assert_created_events(events: list[dict[str, Any]]) -> None:
    """session.created, optionally followed by one session.updated with the
    identical session object, and nothing else."""
    types = [e["type"] for e in events]
    assert types in (["session.created"], ["session.created", "session.updated"]), types
    if len(events) == 2:
        assert events[1].get("session") == events[0]["session"]


# Every test starts with a free slot: conftest's autouse ``_slot_idle``.


# ---------------------------------------------------------------------------
# Handshake
# ---------------------------------------------------------------------------


async def test_bearer_header_authenticates_case_insensitive_scheme(gateway):
    """ws-handshake-auth-bearer, ws-handshake-subprotocol-echobridge, transport-limits

    The auth scheme is case-insensitive (RFC 7235).  With no subprotocol
    offered, none is selected.  Works with and without permessage-deflate.
    """
    for scheme, compression in (("Bearer", None), ("bearer", "deflate"), ("BEARER", "deflate")):
        ws = await _open(gateway, bearer=None, headers={"Authorization": f"{scheme} {BB_TOKEN}"},
                         compression=compression)
        try:
            assert ws.conn.subprotocol is None
            assert ws.conn.response.headers.get("Sec-WebSocket-Protocol") is None
            created = await _create(ws)
            assert created["type"] == "session.created"
            await _session_close(ws)
        finally:
            await _abort_quietly(ws)


async def test_subprotocol_token_authenticates(gateway):
    """ws-handshake-auth-subprotocol, ws-handshake-subprotocol-echobridge

    Browser style: no Authorization header, the token rides in a
    ``token.<token>`` subprotocol.  The token item is never selected/echoed.
    """
    ws = await _open(gateway, bearer=None, subprotocols=["echobridge", f"token.{BB_TOKEN}"])
    try:
        assert ws.conn.subprotocol == "echobridge"
        await _create(ws)
        await _session_close(ws)
    finally:
        await _abort_quietly(ws)

    ws = await _open(gateway, bearer=None, subprotocols=[f"token.{BB_TOKEN}"])
    try:
        assert ws.conn.subprotocol is None
        echoed = ws.conn.response.headers.get("Sec-WebSocket-Protocol") or ""
        assert BB_TOKEN not in echoed
        await _create(ws)
        await _session_close(ws)
    finally:
        await _abort_quietly(ws)


async def test_echobridge_subprotocol_selected_only_when_offered(gateway):
    """ws-handshake-subprotocol-echobridge"""
    ws = await _open(gateway, subprotocols=["echobridge"])
    try:
        assert ws.conn.subprotocol == "echobridge"
        await _create(ws)
        await _session_close(ws)
    finally:
        await _abort_quietly(ws)

    ws = await _open(gateway, subprotocols=["something-else", "echobridge"])
    try:
        assert ws.conn.subprotocol == "echobridge"
        await _session_close(ws)
    finally:
        await _abort_quietly(ws)


REJECTED_CREDENTIALS = {
    "no-credentials": dict(bearer=None),
    "wrong-bearer": dict(bearer="wrong-token"),
    "bearer-with-suffix": dict(bearer=BB_TOKEN + "x"),
    "bearer-prefix-of-token": dict(bearer=BB_TOKEN[:-1]),
    "empty-bearer": dict(bearer=None, headers={"Authorization": "Bearer"}),
    "token-without-scheme": dict(bearer=None, headers={"Authorization": BB_TOKEN}),
    "basic-auth-with-token": dict(
        bearer=None,
        headers={"Authorization": "Basic " + base64.b64encode(f"user:{BB_TOKEN}".encode()).decode()},
    ),
    "wrong-subprotocol-token": dict(bearer=None, subprotocols=["echobridge", "token.wrong-token"]),
    "empty-subprotocol-token": dict(bearer=None, subprotocols=["echobridge", "token."]),
    "bare-token-as-subprotocol": dict(bearer=None, subprotocols=["echobridge", BB_TOKEN]),
}


@pytest.mark.parametrize("case", sorted(REJECTED_CREDENTIALS))
async def test_bad_or_missing_credentials_get_http_403(gateway, case):
    """ws-handshake-auth-reject-403

    The upgrade is refused at the HTTP level (403, no 101), for both auth
    styles, and a refused client never takes the slot.
    """
    status = await _status(gateway, **REJECTED_CREDENTIALS[case])
    assert status == 403
    assert await _active(gateway) is None


async def test_bearer_header_takes_precedence_over_subprotocol_token(gateway):
    """ws-handshake-auth-precedence

    A presented-but-wrong Bearer credential is not rescued by a correct
    subprotocol token.  A non-Bearer Authorization header is not a credential,
    so the subprotocol token is used.
    """
    status = await _status(gateway, bearer="wrong-token",
                           subprotocols=["echobridge", f"token.{BB_TOKEN}"])
    assert status == 403

    basic = "Basic " + base64.b64encode(b"aladdin:opensesame").decode()
    ws = await _open(gateway, bearer=None, headers={"Authorization": basic},
                     subprotocols=["echobridge", f"token.{BB_TOKEN}"])
    try:
        assert ws.conn.subprotocol == "echobridge"
        await _create(ws)
        await _session_close(ws)
    finally:
        await _abort_quietly(ws)


async def test_only_the_echobridge_ws_path_upgrades(gateway):
    """ws-handshake-endpoint-path

    Other paths (including a trailing slash) are refused with a 4xx; a plain
    GET of the WS path is not a WebSocket; GET / advertises the WS path.
    """
    for path in ("/ws", "/echobridge/ws/", "/echobridge", "/echobridge/ws/extra", "/"):
        status = await _status(gateway, path=path)
        assert 400 <= status < 500, (path, status)
    plain = await _http(gateway, "/echobridge/ws")
    assert 400 <= plain.status_code < 500
    index = await _http(gateway, "/")
    assert index.status_code == 200
    assert index.json()["ws"] == "/echobridge/ws"
    assert await _status(gateway) == 101


async def test_origin_and_proxy_headers_do_not_affect_acceptance(gateway):
    """ws-handshake-no-origin-check"""
    headers = {
        "Origin": "http://evil.example",
        "X-Forwarded-For": "203.0.113.9",
        "X-Forwarded-Proto": "https",
        "Tailscale-User-Login": "someone@example.com",
        "Tailscale-User-Name": "Someone",
    }
    ws = await _open(gateway, headers=headers)
    try:
        created = await _create(ws)
        assert created["type"] == "session.created"
        await _session_close(ws)
    finally:
        await _abort_quietly(ws)


# ---------------------------------------------------------------------------
# Single-device slot
# ---------------------------------------------------------------------------


async def test_second_device_is_closed_with_1013_busy(gateway):
    """slot-busy-1013

    While device A holds a created session, device B's upgrade succeeds and
    is then closed with 1013 'busy' and no events; A is unaffected.
    """
    a = await _open(gateway, headers={"X-Device-Id": "bb-dev-a"})
    try:
        await _create(a)
        n = a.index()
        b = await _open(gateway, headers={"X-Device-Id": "bb-dev-b"})
        try:
            await _closed(b, 5)
            assert b.close_code == 1013
            assert "busy" in b.close_reason.lower()
            assert b.events == []
        finally:
            await _abort_quietly(b)
        await asyncio.sleep(0.5)
        assert a.events[n:] == []
        assert not a.closed.is_set()
        await _assert_slot_held(gateway)
        assert (await _session_close(a)) < 1.0
        assert a.events[-1].data["reason"] == "client"
    finally:
        await _abort_quietly(a)


async def test_same_device_reconnect_supersedes_old_session(gateway):
    """slot-supersede-same-device, session-closed-reasons

    The old socket (even mid-response) gets session.closed{superseded} as its
    last event and close 1000; the new socket works and never sees the old
    response's events.
    """
    a1 = await _open(gateway, headers={"X-Device-Id": "bb-dev-x"})
    a2: Ws | None = None
    try:
        old = await _create(a1)
        n = a1.index()
        await a1.send(_greeting(LONG_GREETING))
        await a1.wait_for("response.output_audio.delta", after=n, timeout=30)
        a2 = await _open(gateway, headers={"X-Device-Id": "bb-dev-x"})
        closed = await a1.wait_for("session.closed", after=n, timeout=5)
        assert closed.data["reason"] == "superseded"
        await _closed(a1, 5)
        assert a1.close_code == 1000
        assert a1.events[-1].type == "session.closed"

        created = await _create(a2)
        assert created["session"]["id"] and created["session"]["id"] != old["session"]["id"]
        await _assert_slot_held(gateway)
        await asyncio.sleep(1.0)
        assert not [e.type for e in a2.events if e.type.startswith("response.")]
        await _session_close(a2)
    finally:
        await _abort_quietly(a1)
        if a2 is not None:
            await _abort_quietly(a2)


async def test_device_id_comes_from_header_then_query(gateway):
    """slot-device-id-resolution, slot-busy-1013, slot-supersede-same-device

    X-Device-Id wins over ?device_id=; ?device_id= alone also identifies the
    device (browser probe / bench tools).  Shown by behaviour only: a client
    with the same device id supersedes, any other gets 1013.
    """
    a = await _open(gateway, headers={"X-Device-Id": "bb-dev-h"}, query="device_id=bb-dev-q")
    others: list[Ws] = []
    try:
        await _create(a)
        await _assert_slot_held(gateway)

        # Not bb-dev-q (the query value): that device is busy-rejected ...
        b = await _open(gateway, query="device_id=bb-dev-q")
        others.append(b)
        await _closed(b, 5)
        assert b.close_code == 1013
        assert not a.closed.is_set()

        # ... but bb-dev-h (the header value) is the same device: superseded.
        a2 = await _open(gateway, headers={"X-Device-Id": "bb-dev-h"})
        others.append(a2)
        closed = await a.wait_for("session.closed", timeout=5)
        assert closed.data["reason"] == "superseded"
        await _create(a2)
        await _session_close(a2)
        await _wait_released(gateway, 5)

        # The query alone names the device: the same id by header supersedes.
        c = await _open(gateway, query="device_id=bb-dev-q")
        others.append(c)
        await _create(c)
        await _assert_slot_held(gateway)
        d = await _open(gateway, headers={"X-Device-Id": "bb-dev-q"})
        others.append(d)
        closed = await c.wait_for("session.closed", timeout=5)
        assert closed.data["reason"] == "superseded"
        await _create(d)
        await _session_close(d)
    finally:
        for ws in [a, *others]:
            await _abort_quietly(ws)


async def test_abrupt_disconnect_releases_slot(gateway):
    """slot-disconnect-release

    A TCP drop, or a WS close without session.close, frees the slot promptly
    so another device can connect.
    """
    a = await _open(gateway, headers={"X-Device-Id": "bb-rel-a"})
    await _create(a)
    a.conn.transport.abort()
    await _wait_released(gateway, 5)
    await _abort_quietly(a)

    b = await _open(gateway, headers={"X-Device-Id": "bb-rel-b"})
    try:
        await _create(b)
        await b.conn.close()  # close handshake, but no session.close
    finally:
        await _abort_quietly(b)
    await _wait_released(gateway, 5)

    c = await _open(gateway, headers={"X-Device-Id": "bb-rel-c"})
    try:
        await _create(c)
        assert not c.closed.is_set()
        await _session_close(c)
    finally:
        await _abort_quietly(c)


async def test_healthz_and_metrics_track_the_slot(gateway):
    """slot-healthz-metrics-tracking

    deploy/asr-probe.sh string-matches ``"active":null`` in /healthz, and the
    Windows watchdog reads ``active`` (null or not); /metrics exposes the same
    as a gauge.  The fields inside a non-null ``active`` are not frozen.
    """
    await _wait_released(gateway, 10)
    idle = await _http(gateway, "/healthz")
    assert idle.json()["active"] is None
    assert '"active":null' in idle.text
    assert _metric((await _http(gateway, "/metrics")).text, "echobridge_active_session") == 0

    ws = await _open(gateway, headers={"X-Device-Id": "bb-dev-health"})
    try:
        await _create(ws)
        await _assert_slot_held(gateway)
        assert _metric((await _http(gateway, "/metrics")).text, "echobridge_active_session") == 1
        await _session_close(ws)
    finally:
        await _abort_quietly(ws)
    await _wait_released(gateway, 5)
    assert '"active":null' in (await _http(gateway, "/healthz")).text
    assert _metric((await _http(gateway, "/metrics")).text, "echobridge_active_session") == 0


# ---------------------------------------------------------------------------
# Session lifecycle
# ---------------------------------------------------------------------------


async def test_session_created_then_updated_with_same_session(ws):
    """session-created-shape, android-fields-read, timing-client-assumptions

    session.created is the first event and carries session.id (read by the
    app) and the voice fields from docs/VOICES.md.  session.updated is
    optional (docs/PLAN.md §4.3 "可不发"; the app ignores it): if sent, it
    comes once, right after session.created, with the identical session
    object.  The ``model`` echo is not frozen (no client reads it).
    """
    t0 = await ws.send(_create_event())
    created, _ = await _wait_created(ws, timeout=8)
    assert created.t - t0 < 3.0
    assert ws.events[0] == created
    s = created.data["session"]
    assert isinstance(s["id"], str) and s["id"]
    assert s["voice"] == "mingyue_v1"
    assert isinstance(s["voice_name"], str) and s["voice_name"]
    assert s["voice_fallback"] is False
    await ws.quiet(1.0)
    assert ws.of_type("session.created") == [created]
    assert len(ws.of_type("session.updated")) <= 1
    await _session_close(ws)


async def test_voice_resolution_and_fallback_flag(gateway):
    """session-voice-resolution, session-created-shape

    Known id -> that voice; omitted/empty -> default without fallback; unknown
    id -> default with voice_fallback=true; voice_name matches GET /voices.
    Every connection gets its own session id.  A known non-default voice
    also speaks: its greeting is speech-like audio of the right length.

    That the audio is in the *requested* voice is not checked: measured on
    the Python gateway (2026-12-18, 6 texts x 2 runs), the registered voices
    (月月/汐汐/糯糯) differ in median F0 and in mean MFCCs no more than two
    syntheses of one text in one voice do, so no acoustic threshold
    separates them reliably.
    """
    reg = (await _http(gateway, "/voices", headers={"Authorization": f"Bearer {BB_TOKEN}"})).json()
    default = reg["default"]
    names = {v["id"]: v["name"] for v in reg["voices"]}
    other = next((vid for vid in names if vid != default), None)

    def with_voice(voice: Any, include: bool = True) -> dict[str, Any]:
        body = default_session()
        body["audio"] = {"input": {"format": {"type": "pcm", "rate": 16000}},
                         "output": {"format": {"type": "pcm_s16le", "rate": 24000}}}
        if include:
            body["audio"]["output"]["voice"] = voice
        return body

    cases = [
        ("omitted", with_voice(None, include=False), default, False),
        ("empty", with_voice(""), default, False),
        ("unknown", with_voice("bb_no_such_voice_v9"), default, True),
        ("default", with_voice(default), default, False),
    ]
    if other is not None:
        cases.append(("known-non-default", with_voice(other), other, False))

    ids = set()
    for label, body, expect_voice, expect_fallback in cases:
        ws = await _open(gateway, headers={"X-Device-Id": "bb-voice"})
        try:
            await ws.send(_create_event(body))
            created, _ = await _wait_created(ws)
            s = created.data["session"]
            assert s["voice"] == expect_voice, label
            assert s["voice_name"] == names[expect_voice], label
            assert s["voice_fallback"] is expect_fallback, label
            ids.add(s["id"])
            if label == "known-non-default":
                n = ws.index()
                await ws.send(_greeting())
                done = await ws.wait_for("response.done", after=n, timeout=60)
                pcm = b"".join(base64.b64decode(e.data["delta"]) for e in ws.events[n:]
                               if e.type == "response.output_audio.delta"
                               and e.data.get("response_id") == done.data.get("response_id"))
                assert_speech_like(pcm, GREETING)
            await _session_close(ws)
        finally:
            await _abort_quietly(ws)
    assert len(ids) == len(cases)


async def test_second_session_create_is_ignored(gateway, fake_llm):
    """session-duplicate-create-ignored

    No second session.created (nor session.updated), no error; persona and
    tools keep the values from the first create.
    """
    ws = await _open(gateway, headers={"X-Device-Id": "bb-dup"})
    try:
        await ws.send(_create_event(instructions="你是测试角色甲，名字叫阿甲。"))
        _, updated = await _wait_created(ws)
        n = ws.index()
        await ws.send(_create_event(instructions="你是测试角色乙，名字叫阿乙。",
                                    tools=[SET_EMOTION_TOOL]))
        assert await ws.quiet(1.5) == []
        await ws.say(load_pcm16k(QUESTION))
        await ws.wait_for(ASR_COMPLETED, after=n, timeout=30)
        await ws.wait_done(after=n, timeout=60)
        assert len(ws.of_type("session.created")) == 1
        assert len(ws.of_type("session.updated")) == (0 if updated is None else 1)
        assert not ws.of_type("error")
        req = fake_llm.chat_requests()[-1]
        system = req.system_text()
        assert "阿甲" in system and "阿乙" not in system
        tools = (req.body.get("tools") or []) if isinstance(req.body, dict) else []
        assert "set_emotion" not in json.dumps(tools)
        await _session_close(ws)
    finally:
        await _abort_quietly(ws)


FIRST_EVENTS = {
    "audio-append": {"type": "input_audio_buffer.append",
                     "audio": base64.b64encode(silence(20)).decode()},
    "response-cancel": {"type": "response.cancel", "event_id": "bb_x"},
    "session-update": {"type": "session.update", "session": {}},
    "tool-result": {"type": "conversation.item.create", "items": []},
    "unknown-type": {"type": "bb.unknown.event"},
    "missing-type": {"event_id": "bb_x"},
    "non-string-type": {"type": 7},
}


@pytest.mark.parametrize("case", sorted(FIRST_EVENTS))
async def test_first_event_other_than_create_is_fatal(gateway, case):
    """session-first-event-must-be-create, session-error-event, session-closed-reasons

    error{code:'protocol', fatal:true} then session.closed{protocol}, then
    close 1000.
    """
    ws = await _open(gateway)
    try:
        await ws.send(FIRST_EVENTS[case])
        closed = await ws.wait_for("session.closed", timeout=5)
        await _closed(ws, 5)
        assert ws.types() == ["error", "session.closed"]
        _assert_protocol_error(ws.events[0].data)
        assert closed.data["reason"] == "protocol"
        assert ws.close_code == 1000
    finally:
        await _abort_quietly(ws)


async def test_first_event_session_close_closes_cleanly(gateway):
    """session-first-event-must-be-create, session-close"""
    ws = await _open(gateway)
    try:
        dt = await _session_close(ws)
        assert ws.types() == ["session.closed"]
        assert ws.events[0].data["reason"] == "client"
        assert ws.close_code == 1000
        assert dt < 1.0
    finally:
        await _abort_quietly(ws)


MISSING_SESSION = {
    "absent": {"type": "session.create", "event_id": "bb_create"},
    "string": {"type": "session.create", "event_id": "bb_create", "session": "x"},
    "null": {"type": "session.create", "event_id": "bb_create", "session": None},
    "list": {"type": "session.create", "event_id": "bb_create", "session": []},
}


@pytest.mark.parametrize("case", sorted(MISSING_SESSION))
async def test_session_create_without_session_object_is_fatal(gateway, case):
    """session-create-missing-session, session-error-event, session-closed-reasons"""
    ws = await _open(gateway)
    try:
        await ws.send(MISSING_SESSION[case])
        closed = await ws.wait_for("session.closed", timeout=5)
        await _closed(ws, 5)
        assert ws.types() == ["error", "session.closed"]
        _assert_protocol_error(ws.events[0].data)
        assert closed.data["reason"] == "protocol"
        assert ws.close_code == 1000
    finally:
        await _abort_quietly(ws)


@pytest.mark.xdist_group("mixed")
async def test_no_first_frame_times_out(start_gateway):
    """session-first-frame-timeout, session-closed-reasons

    A client that sends nothing gets session.closed{timeout} and close 1000
    after the first-frame deadline (10 s in the Python gateway).  The bounds
    leave room for any sane deadline: at least 2 s (enough for a slow client;
    the app sends session.create at once) and at most 15 s.  Any frame restarts
    the deadline, a pong too, so this needs the real ping interval of 20 s.
    """
    gateway = start_gateway(MIXED_SETTINGS)
    t0 = time.monotonic()
    ws = await _open(gateway, headers={"X-Device-Id": "bb-silent"})
    try:
        closed = await ws.wait_for("session.closed", timeout=25)
        await _closed(ws, 5)
        elapsed = closed.t - t0
        assert 2.0 <= elapsed <= 15.0, elapsed
        assert ws.types() == ["session.closed"]
        assert closed.data["reason"] == "timeout"
        assert ws.close_code == 1000
    finally:
        await _abort_quietly(ws)
    await _wait_released(gateway, 5)


async def test_unsupported_upstream_events_are_ignored(session, fake_llm):
    """session-ignored-upstream-types

    After create, unknown/unsupported events produce no error, do not end the
    session and never start a turn (text input is not a turn).
    """
    n = session.index()
    for event in (
        {"type": "session.update", "session": {"instructions": "改一下"}},
        {"type": "response.create"},
        {"type": "input_audio_buffer.commit"},
        {"type": "input_audio_buffer.clear"},
        {"type": "conversation.item.create",
         "item": {"type": "message", "role": "user",
                  "content": [{"type": "input_text", "text": "给我讲个笑话"}]}},
        {"type": "conversation.item.create",
         "items": [{"type": "message", "role": "user",
                    "content": [{"type": "input_text", "text": "给我讲个笑话"}]}]},
        {"type": "conversation.item.create"},
        {"type": "bb.unknown.event", "foo": 1},
        {"type": 123},
        {"event_id": "bb_no_type"},
    ):
        await session.send(event)
    extra = await session.quiet(2.0)
    bad = [e.type for e in extra
           if e.type in ("error", "session.closed")
           or e.type.startswith("response.") or e.type.startswith("conversation.")]
    assert bad == []
    assert not session.closed.is_set()
    assert not [r for r in fake_llm.chat_requests()
                if "讲个笑话" in json.dumps(r.body, ensure_ascii=False)]
    assert await _session_close(session) < 1.0
    assert session.events[-1].data["reason"] == "client"


async def test_downstream_frames_are_json_text_with_unique_event_ids(gateway):
    """session-event-envelope

    Every downstream frame is a text frame holding a JSON object with a string
    type and a non-empty event_id unique within the connection; response
    events carry the same non-empty response_id.  (The same envelope check
    runs over a voice turn with a tool hop and a cancel in
    test_android_read_fields.)
    """
    ws = await _open(gateway, headers={"X-Device-Id": "bb-envelope"})
    try:
        await _create(ws)
        n = ws.index()
        await ws.send(_greeting())
        await ws.wait_for("response.done", after=n, timeout=60)
        await _session_close(ws)
    finally:
        await _abort_quietly(ws)
    datas = check_envelope(ws.raw_frames)
    responses = [d for d in datas if d["type"].startswith("response.")]
    assert responses
    rids = {d.get("response_id") for d in responses}
    assert len(rids) == 1
    rid = rids.pop()
    assert isinstance(rid, str) and rid
    assert datas[-1]["type"] == "session.closed"


async def test_session_close_when_idle(session):
    """session-close, session-closed-reasons, timing-client-assumptions

    session.closed{client} is the only reply, within the app's 1 s wait, then
    close 1000.  A repeated close produces nothing more.
    """
    n = session.index()
    t0 = await session.send({"type": "session.close", "event_id": "bb_close_1"})
    try:
        await session.send({"type": "session.close", "event_id": "bb_close_2"})
    except websockets.ConnectionClosed:
        pass
    closed = await session.wait_for("session.closed", after=n, timeout=5)
    await _closed(session, 5)
    assert closed.t - t0 < 1.0
    assert [e.type for e in session.events[n:]] == ["session.closed"]
    assert closed.data["reason"] == "client"
    assert session.close_code == 1000


async def test_session_close_mid_response(gateway):
    """session-close, timing-client-assumptions

    Mid-audio, session.close still answers within 1 s; session.closed is the
    last event (no audio after it) and the socket closes with 1000.
    """
    ws = await _open(gateway, headers={"X-Device-Id": "bb-close-mid"})
    try:
        await _create(ws)
        n = ws.index()
        await ws.send(_greeting(LONG_GREETING))
        await ws.wait_for("response.output_audio.delta", after=n, timeout=30)
        m = ws.index()
        t0 = await ws.send({"type": "session.close", "event_id": "bb_close"})
        closed = await ws.wait_for("session.closed", after=m, timeout=5)
        await _closed(ws, 5)
        assert closed.t - t0 < 1.0
        assert closed.data["reason"] == "client"
        assert ws.events[-1].type == "session.closed"
        assert ws.close_code == 1000
    finally:
        await _abort_quietly(ws)


MALFORMED = {
    "not-json": "this is not json",
    "json-array": "[]",
    "json-string": '"session.create"',
    "json-number": "42",
    "binary": b"\x00\xff\x10junk",
}


@pytest.mark.parametrize("before_create", [False, True], ids=["after-create", "first-frame"])
@pytest.mark.parametrize("case", sorted(MALFORMED))
async def test_malformed_frame_ends_session(gateway, case, before_create):
    """session-malformed-frame-abort

    A frame that is not a JSON object (or any binary frame) ends the session:
    the socket is closed, nothing but error/session.closed may follow, and the
    slot is released for the next client.  (Python closes abnormally with no
    events; the close code is not frozen.)
    """
    ws = await _open(gateway, headers={"X-Device-Id": "bb-malformed"})
    try:
        if not before_create:
            await _create(ws)
        n = ws.index()
        await ws.send_raw(MALFORMED[case])
        await _closed(ws, 5)
        assert {e.type for e in ws.events[n:]} <= {"error", "session.closed"}
    finally:
        await _abort_quietly(ws)
    await _wait_released(gateway, 5)
    nxt = await _open(gateway, headers={"X-Device-Id": "bb-after-malformed"})
    try:
        await _create(nxt)
        await _session_close(nxt)
    finally:
        await _abort_quietly(nxt)


async def test_llm_failure_never_sends_error_event(session, fake_llm):
    """session-error-event

    error is reserved for fatal protocol errors: an upstream LLM failure ends
    the turn but sends no error event and keeps the session open.
    """
    fake_llm.reset(Reply(status=500))
    n = session.index()
    await session.say(load_pcm16k(QUESTION))
    await session.wait_for(ASR_COMPLETED, after=n, timeout=30)
    await session.wait_done(after=n, timeout=60)
    await session.quiet(0.5)
    assert not session.of_type("error")
    assert not session.closed.is_set()
    await _session_close(session)


async def test_client_disconnect_aborts_upstream_llm_stream(gateway, session, fake_llm):
    """session-disconnect-aborts-upstream, slot-disconnect-release

    Dropping the socket mid-answer closes the connection of every chat
    request still streaming, and no new LLM request follows.  Idle keep-alive
    connections (a pool shared across sessions, a prewarm) are not frozen.
    """
    long_text = "我想想，这个问题挺有意思的。" * 20
    fake_llm.reset(Reply(text=long_text, chunk_delay_s=0.1))
    n = session.index()
    await session.say(load_pcm16k(QUESTION))
    await session.wait_for("response.output_text.delta", after=n, timeout=45)
    reqs = fake_llm.chat_requests()
    in_flight = [r for r in reqs if not r.completed]
    assert [r for r in in_flight if not r.aborted], "no chat stream in flight at the disconnect"
    session.conn.transport.abort()

    still_open = [r.conn_id for r in in_flight if not await fake_llm.wait_conn_closed(r.conn_id, 5)]
    assert not still_open, f"upstream LLM stream(s) still open on connection(s) {still_open}"
    await asyncio.sleep(2.0)
    assert len(fake_llm.chat_requests()) == len(reqs)
    await _wait_released(gateway, 5)


async def test_android_read_fields(gateway, fake_llm):
    """android-fields-read

    The exact field names the app reads: session.created.session.id,
    transcription.completed.transcript, function_call_arguments.done
    items[].call_id/name/arguments, output_text.delta.delta,
    output_text.done.text, output_audio.delta.delta (base64 PCM16),
    response.done once and after audio.done, response.canceled.

    session-event-envelope: every frame of this session (transcription,
    tool-call, audio, canceled and closed events included) is a JSON-object
    text frame with a type and a non-empty event_id unique within the
    connection.
    """

    def reply(req):
        if any(m.get("role") == "tool" for m in req.messages):
            return Reply(text="好呀，我现在很开心。")
        return Reply(text="", tool_calls=[ToolCallSpec("set_emotion", {"emotion": "happy"}, "call_bb_emotion")])

    fake_llm.reset(reply)
    ws = await _open(gateway, headers={"X-Device-Id": "bb-android"})
    try:
        created = await _create(ws, tools=[SET_EMOTION_TOOL])
        assert isinstance(created["session"]["id"], str) and created["session"]["id"]

        n = ws.index()
        await ws.say(load_pcm16k(QUESTION))
        asr = await ws.wait_for(ASR_COMPLETED, after=n, timeout=30)
        assert isinstance(asr.data["transcript"], str) and asr.data["transcript"].strip()

        call = await ws.wait_for("response.function_call_arguments.done", after=n, timeout=45)
        items = call.data["items"]
        assert isinstance(items, list) and len(items) == 1
        item = items[0]
        assert isinstance(item["call_id"], str) and item["call_id"]
        assert item["name"] == "set_emotion"
        assert isinstance(item["arguments"], str)
        assert json.loads(item["arguments"]) == {"emotion": "happy"}
        await ws.send({"type": "conversation.item.create", "event_id": "bb_tool", "items": [
            {"type": "message", "role": "tool", "call_id": item["call_id"],
             "content": [{"type": "input_text", "text": "ok"}]}]})

        final = await ws.wait_for("response.done", after=n, timeout=60,
                                  where=lambda d: d.get("response_id") != call.data.get("response_id"))
        rid = final.data["response_id"]
        evs = [e for e in ws.events[n:] if e.data.get("response_id") == rid]
        types = [e.type for e in evs]
        deltas = [e for e in evs if e.type == "response.output_text.delta"]
        assert deltas and all(isinstance(e.data["delta"], str) for e in deltas)
        text_done = [e for e in evs if e.type == "response.output_text.done"]
        assert len(text_done) == 1 and isinstance(text_done[0].data["text"], str)
        audio = [e for e in evs if e.type == "response.output_audio.delta"]
        assert audio
        for e in audio:
            pcm = base64.b64decode(e.data["delta"], validate=True)
            assert pcm and len(pcm) % 2 == 0
        assert types.count("response.done") == 1 and types[-1] == "response.done"
        assert types.index("response.output_audio.started") < types.index("response.output_audio.delta")
        assert types.index("response.output_audio.done") < types.index("response.done")

        m = ws.index()
        await ws.send(_greeting(LONG_GREETING))
        first = await ws.wait_for("response.output_audio.delta", after=m, timeout=30)
        await ws.send({"type": "response.cancel", "event_id": "bb_cancel"})
        canceled = await ws.wait_for("response.canceled", after=m, timeout=5)
        assert canceled.data["response_id"] == first.data["response_id"]
        await _session_close(ws)
    finally:
        await _abort_quietly(ws)

    datas = check_envelope(ws.raw_frames)
    seen = {d["type"] for d in datas}
    for type_ in ("session.created", "conversation.item.input_audio_transcription.started", ASR_COMPLETED,
                  "response.function_call_arguments.done", "response.output_audio.delta",
                  "response.canceled", "session.closed"):
        assert type_ in seen, (type_, sorted(seen))
    assert datas[-1]["type"] == "session.closed"


async def test_declared_audio_formats_are_ignored(gateway):
    """ext-audio-format-fixed

    A Doubao-shaped create with arbitrary input/output formats and extension
    extras is accepted; output is still pcm_s16le 24 kHz in 20 ms (960 B)
    frames, and input is still read as 16 kHz PCM16.
    """
    body = default_session()
    body["audio"] = {
        "input": {"format": {"type": "opus", "rate": 48000, "channel": 2}},
        "output": {"format": {"type": "ogg_opus", "rate": 16000, "bit_rate": 32000},
                   "voice": "mingyue_v1"},
    }
    event = {"type": "session.create", "event_id": "bb_create", "session": body,
             "extension": {"asr": {"extra": {"enable_punc": False}},
                           "tts": {"extra": {"speed_ratio": 2.0, "emotion": "angry"}},
                           "dialog": {"extra": {"enable_loudness_norm": False, "bot_name": "x"}}}}
    ws = await _open(gateway, headers={"X-Device-Id": "bb-format"})
    try:
        await ws.send(event)
        created, _ = await _wait_created(ws)
        assert isinstance(created.data["session"]["id"], str) and created.data["session"]["id"]

        n = ws.index()
        await ws.send(_greeting())
        started = await ws.wait_for("response.output_audio.started", after=n, timeout=30)
        assert started.data["format"] == {"type": "pcm_s16le", "rate": 24000}
        await ws.wait_for("response.done", after=n, timeout=60)
        sizes = [len(base64.b64decode(e.data["delta"])) for e in ws.events[n:]
                 if e.type == "response.output_audio.delta"]
        assert sizes and all(s == 960 for s in sizes), sorted(set(sizes))

        m = ws.index()
        await ws.say(load_pcm16k(QUESTION))
        asr = await ws.wait_for(ASR_COMPLETED, after=m, timeout=30)
        transcript = asr.data["transcript"]
        assert "今天" in transcript or "怎么样" in transcript, transcript
        await ws.wait_done(after=m, timeout=60)
        await _session_close(ws)
    finally:
        await _abort_quietly(ws)


async def test_client_timing_budgets(gateway):
    """timing-client-assumptions

    Android: 5 s to connect, 8 s to session.created, 1 s to session.closed;
    bench_gateway: greeting audio within 15 s.
    """
    t0 = time.monotonic()
    ws = await _open(gateway, headers={"X-Device-Id": "bb-timing"})
    try:
        assert time.monotonic() - t0 < 5.0
        t1 = await ws.send(_create_event())
        created = await ws.wait_for("session.created", timeout=8)
        assert created.t - t1 < 3.0
        n = ws.index()
        t2 = await ws.send(_greeting())
        started = await ws.wait_for("response.output_audio.started", after=n, timeout=15)
        assert started.t - t2 < 15.0
        await ws.wait_for("response.done", after=n, timeout=60)
        assert await _session_close(ws) < 1.0
    finally:
        await _abort_quietly(ws)


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------


async def test_invalid_utf8_text_frame_fails_the_connection(gateway):
    """transport-limits

    A text frame with invalid UTF-8 fails the connection (RFC 6455: close
    1007 if a close frame is sent at all); the slot is released.
    """
    raw = await RawWs.connect(gateway, headers={"X-Device-Id": "bb-utf8"})
    try:
        _assert_created_events(_text_events(await _raw_create(raw)))
        await raw.send_frame(0x1, b'{"type":"\xff\xfe"}')
        after = await raw.read_until(lambda f: f[0] == 0x8, 5)
        assert {e["type"] for e in _text_events(after)} <= {"error", "session.closed"}
        closes = [data for op, data in after if op == 0x8]
        if closes and len(closes[0]) >= 2:
            assert int.from_bytes(closes[0][:2], "big") == 1007
        else:
            assert not after or after[-1][0] != 0x1  # the socket ended
    finally:
        raw.close()
    await _wait_released(gateway, 5)


async def test_oversized_message_ends_session_but_not_gateway(gateway):
    """transport-limits

    A well-formed message over the 16 MiB limit (an input_audio_buffer.append
    carrying 17 MiB of base64 silence) ends that session: close 1009 (message
    too big) if a close frame is sent at all, nothing but error/session.closed
    before it.  The slot is released and the gateway keeps serving.  A target
    without a message size limit would take the audio and stay open.
    """
    pcm = bytes(17 * 1024 * 1024 * 3 // 4)  # base64 of this is exactly 17 MiB
    frame = json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()})
    assert len(frame.encode()) > 17 * 1024 * 1024
    ws = await _open(gateway, headers={"X-Device-Id": "bb-big"}, compression=None)
    try:
        await _create(ws)
        n = ws.index()
        try:
            await ws.send_raw(frame)
        except websockets.ConnectionClosed:
            pass
        await _closed(ws, 20)
        # websockets reports 1006 when the peer closed TCP without a close frame.
        assert ws.close_code in (1009, 1006), (ws.close_code, ws.close_reason)
        assert {e.type for e in ws.events[n:]} <= {"error", "session.closed"}
    finally:
        await _abort_quietly(ws)
    await _wait_released(gateway, 10)
    assert (await _http(gateway, "/healthz")).status_code == 200
    nxt = await _open(gateway, headers={"X-Device-Id": "bb-after-big"})
    try:
        await _create(nxt)
        await _session_close(nxt)
    finally:
        await _abort_quietly(nxt)


async def test_large_session_create_is_accepted(gateway):
    """transport-limits

    A long persona (~100 KB of UTF-8 instructions) fits in one message.
    """
    instructions = "你是一个温柔的语音助手，说话简短自然。" * 1800
    assert len(instructions.encode()) > 90_000
    ws = await _open(gateway, headers={"X-Device-Id": "bb-large-create"})
    try:
        created = await _create(ws, instructions=instructions)
        assert created["session"]["id"]
        await _session_close(ws)
    finally:
        await _abort_quietly(ws)


@pytest.mark.slow
async def test_idle_session_with_responsive_client_stays_open(gateway):
    """transport-keepalive-ping

    The server pings an idle connection (first ping within 1.5 intervals); a client
    that answers stays connected well past the dead-client cutoff, with no
    application idle timeout.
    """
    raw = await RawWs.connect(gateway, headers={"X-Device-Id": "bb-idle"})
    try:
        await raw.send_json(_create_event())
        t0 = time.monotonic()
        pings: list[float] = []
        events: list[dict[str, Any]] = []
        while (left := 2.6 * PING_INTERVAL_S - (time.monotonic() - t0)) > 0:
            try:
                frame = await raw.recv_frame(left)
            except asyncio.TimeoutError:
                break
            assert frame is not None, f"server dropped an idle session after {time.monotonic() - t0:.1f}s"
            op, data = frame
            assert op != 0x8, f"server closed an idle session: {data!r}"
            if op == 0x9:
                pings.append(time.monotonic() - t0)
                await raw.send_frame(0xA, data)
            elif op == 0x1:
                events.append(json.loads(data))
        assert len(pings) >= 2 and pings[0] <= 1.5 * PING_INTERVAL_S, pings
        _assert_created_events(events)

        await raw.send_json({"type": "session.close", "event_id": "bb_close"})
        frames = await raw.read_until(lambda f: f[0] == 0x8, 5)
        assert [e["type"] for e in _text_events(frames)] == ["session.closed"]
        assert frames[-1][0] == 0x8 and int.from_bytes(frames[-1][1][:2], "big") == 1000
    finally:
        raw.close()


@pytest.mark.slow
async def test_unresponsive_client_is_dropped_and_slot_released(gateway):
    """transport-keepalive-ping, slot-disconnect-release

    A client that stops reading (never answers pings) is pinged, then dropped,
    and its slot released within 4 ping intervals.
    """
    await _wait_released(gateway, 10)
    raw = await RawWs.connect(gateway, headers={"X-Device-Id": "bb-dead"})
    try:
        await raw.send_json(_create_event())
        t0 = time.monotonic()
        await asyncio.sleep(1.0)
        await _assert_slot_held(gateway)  # the slot was free before: this client holds it
        while await _active(gateway) is not None:
            assert time.monotonic() - t0 < 4 * PING_INTERVAL_S, "dead client still holds the slot"
            await asyncio.sleep(1.0)
        frames = await raw.read_until(lambda f: False, 5)
        assert 0x9 in [op for op, _ in frames], "no ping before the drop"
    finally:
        raw.close()


def test_skipped_ids():
    """session-receive-loop-serialization"""
    pytest.skip(
        "session-receive-loop-serialization: the Python gateway runs the final "
        "ASR inline in its receive loop so later frames wait behind it; that is "
        "an implementation property (catalogue suspected_bugs), not a client contract"
    )


# ---------------------------------------------------------------------------
# Shutdown (the last test on the MIXED_SETTINGS_2 gateway)
# ---------------------------------------------------------------------------


@pytest.mark.xdist_group("mixed", last=True)
async def test_graceful_shutdown_closes_with_1012(start_gateway, gateway_pool):
    """transport-shutdown-1012, session-closed-reasons

    SIGINT to the gateway closes open sockets with 1012 (service restart);
    nothing but an optional session.closed precedes the close, and the
    process exits on its own.
    """
    gw = start_gateway(MIXED_SETTINGS_2)
    ws = await Ws.connect(gw, headers={"X-Device-Id": "bb-shutdown"})
    try:
        await _create(ws)
        n = ws.index()
        rc = await asyncio.to_thread(gateway_pool.current.stop)
        await _closed(ws, 30)
        assert ws.close_code == 1012
        assert {e.type for e in ws.events[n:]} <= {"session.closed"}
        sigkill = getattr(signal, "SIGKILL", None)
        assert rc is not None and (sigkill is None or rc != -sigkill)
    finally:
        await _abort_quietly(ws)
