"""Protocol-level black-box harness for the EchoBridge gateway.

Everything here talks to the gateway only over WebSocket and HTTP, and plays
the upstream LLM through an OpenAI-compatible fake server.  Nothing imports
``echobridge``: the same suite accepts the Python gateway and the C++ engine.

The gateway under test is started from a command line
(``ECHOBRIDGE_BB_CMD``) with the deployment env file
(``ECHOBRIDGE_BB_ENV_FILE``) plus per-test overrides, so the env-var contract is
part of what is being tested.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shlex
import signal
import socket
import subprocess
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import httpx
import websockets

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Fake OpenAI-compatible LLM
# ---------------------------------------------------------------------------


@dataclass
class ToolCallSpec:
    name: str
    arguments: dict[str, Any] | str = field(default_factory=dict)
    call_id: str = ""


@dataclass
class Reply:
    """One scripted answer to one ``POST .../chat/completions``.

    ``text`` is streamed as ``delta.content`` chunks (``chunks`` overrides the
    split; an entry may be ``(text, delay_s)`` to wait ``delay_s`` after that
    chunk instead of ``chunk_delay_s``).  ``tool_calls`` are streamed after the
    text.  ``first_delay_s`` holds the response *headers* back (a slow
    upstream); ``stall_after_headers_s`` sends headers and then waits before the
    first SSE event (a stalled stream).  ``hang`` never sends anything after
    headers.  ``status`` != 200 returns an error body instead of a stream.
    ``raw_sse`` replaces the generated stream: each block (e.g. ``"data:
    {...}\\n\\n"``, ``": comment\\n\\n"``) is written verbatim as one HTTP chunk,
    ``chunk_delay_s`` apart, and nothing is added (no role event, no
    ``[DONE]`` unless a block carries it).

    Every wait ends early when the client (the gateway) closes the connection;
    the request is then recorded as ``aborted``.
    """

    text: str = "好的。"
    chunks: list[str | tuple[str, float]] | None = None
    tool_calls: list[ToolCallSpec] = field(default_factory=list)
    reasoning: str = ""
    first_delay_s: float = 0.0
    stall_after_headers_s: float = 0.0
    chunk_delay_s: float = 0.02
    status: int = 200
    error_body: str = '{"error":{"message":"scripted failure","type":"server_error"}}'
    hang: bool = False
    close_mid_stream: bool = False
    raw_sse: list[str] | None = None

    def text_chunks(self) -> list[str | tuple[str, float]]:
        if self.chunks is not None:
            return list(self.chunks)
        # Two characters per chunk looks like a real provider's stream.
        return [self.text[i : i + 2] for i in range(0, len(self.text), 2)]


ReplySource = Reply | Callable[["RecordedRequest"], Reply]


@dataclass
class RecordedRequest:
    method: str
    path: str
    headers: dict[str, str]
    body: Any
    conn_id: int
    t: float
    # Filled in while the fake answers (chat requests):
    reply: Reply | None = field(default=None, repr=False)  # the Reply that answered it
    ended_at: float | None = None  # when the fake stopped answering
    completed: bool = False  # the whole answer was written
    aborted: bool = False  # the client closed the connection before the answer ended

    @property
    def is_memkernel_write(self) -> bool:
        """MemKernel background write-path calls (extract/sleep/style) are non-streaming."""
        return (
            self.method == "POST"
            and self.path.rstrip("/").endswith("/chat/completions")
            and isinstance(self.body, dict)
            and not bool(self.body.get("stream", False))
        )

    @property
    def is_chat(self) -> bool:
        return (
            self.method == "POST"
            and self.path.rstrip("/").endswith("/chat/completions")
            and not self.is_memkernel_write
        )

    @property
    def messages(self) -> list[dict[str, Any]]:
        if isinstance(self.body, dict) and isinstance(self.body.get("messages"), list):
            return self.body["messages"]
        return []

    def system_text(self) -> str:
        parts = []
        for message in self.messages:
            if message.get("role") == "system":
                parts.append(_content_text(message.get("content")))
        return "\n".join(parts)

    def last_user_text(self) -> str:
        for message in reversed(self.messages):
            if message.get("role") == "user":
                txt = _content_text(message.get("content"))
                marker = "</recalled_memory>\n\n"
                if marker in txt:
                    txt = txt.split(marker, 1)[1]
                return txt
        return ""


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    return ""


def past_turn(user: str, assistant: str, tools: Iterable[tuple[str, str]] = ()) -> list[dict[str, Any]]:
    """The messages a finished turn leaves in later requests: the user's words with the tool results
    (``(name, result)``) wrapped behind them, then everything the assistant said ("" = nothing)."""
    log = "\n".join(f"[{name}] {result}" for name, result in tools)
    content = f"{user}\n\n<tool_response>\n{log}\n</tool_response>" if log else user
    out: list[dict[str, Any]] = [{"role": "user", "content": content}]
    if assistant:
        out.append({"role": "assistant", "content": assistant})
    return out


def user_turn_of(req: RecordedRequest) -> int:
    """Number of user messages in a chat request (1 for the first user turn)."""
    return sum(1 for m in req.messages if m.get("role") == "user")


def hop_of(req: RecordedRequest) -> int:
    """Tool hop of a chat request: assistant tool_call messages after the last
    user message (0 for the first request of a user turn)."""
    msgs = req.messages
    last = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
    return sum(1 for m in msgs[last + 1 :] if m.get("role") == "assistant" and m.get("tool_calls"))


def route_replies(
    table: dict[int | tuple[int, int], Reply], default: Reply | None = None
) -> Callable[[RecordedRequest], Reply]:
    """A request-dependent reply for ``FakeLLM.respond``.

    Keys are a user turn (``2``) or ``(user turn, tool hop)`` (``(1, 0)``).  A
    duplicated or discarded speculative request then gets the right answer
    too, which a FIFO ``script()`` queue cannot guarantee.
    """
    fallback = default or Reply()

    def route(req: RecordedRequest) -> Reply:
        turn, hop = user_turn_of(req), hop_of(req)
        return table.get((turn, hop), table.get(turn, fallback))  # type: ignore[arg-type]

    return route


@dataclass
class UpstreamConn:
    """One TCP connection the gateway opened to the fake LLM."""

    conn_id: int
    opened_at: float
    closed_at: float | None = None
    closed_by: str = ""  # "client" (the gateway) or "server" (the fake)
    requests: int = 0
    in_flight: bool = False  # a request is being answered right now


class FakeLLM:
    """A tiny HTTP/1.1 server with keep-alive and SSE streaming.

    It runs its own event loop on a daemon thread so that the gateway process
    can talk to it while a test blocks on the WebSocket.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 0, model: str = "bb-model"):
        self.host = host
        self.port = port
        self.model = model
        self.default_reply: ReplySource = Reply()
        self.memkernel_handler: Callable[[RecordedRequest], Reply] | None = None
        self._queue: list[ReplySource] = []
        self._requests: list[RecordedRequest] = []
        self._memkernel_requests: list[RecordedRequest] = []
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._conn_seq = 0
        self._conns: dict[int, UpstreamConn] = {}
        self._readers: dict[int, asyncio.StreamReader] = {}
        self._tasks: set[asyncio.Task] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: asyncio.base_events.Server | None = None
        self._thread: threading.Thread | None = None
        self._writers: set[asyncio.StreamWriter] = set()

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> "FakeLLM":
        ready = threading.Event()

        def run() -> None:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._server = self._loop.run_until_complete(
                asyncio.start_server(self._handle, self.host, self.port)
            )
            self.port = self._server.sockets[0].getsockname()[1]
            ready.set()
            self._loop.run_forever()

        self._thread = threading.Thread(target=run, name="fake-llm", daemon=True)
        self._thread.start()
        if not ready.wait(10):
            raise RuntimeError("fake LLM did not start")
        return self

    def stop(self) -> None:
        if not self._loop:
            return

        async def shutdown() -> None:
            assert self._server is not None
            self._server.close()
            for writer in list(self._writers):
                writer.close()
            # Handlers may still sleep in first_delay_s / stall / hang.
            pending = [t for t in self._tasks if not t.done()]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            await self._server.wait_closed()

        asyncio.run_coroutine_threadsafe(shutdown(), self._loop).result(10)
        self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread:
            self._thread.join(10)
        self._loop = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    @property
    def chat_url(self) -> str:
        return self.base_url + "/chat/completions"

    # -- scripting ---------------------------------------------------------
    def script(self, *replies: ReplySource) -> None:
        """Queue replies; each chat request takes the next one (FIFO).

        Beware: a speculative request the gateway discards also takes one.
        For voice turns prefer ``respond(fn)`` / ``route_replies``.
        """
        with self._lock:
            self._queue.extend(replies)

    def respond(self, fn: ReplySource) -> None:
        """Answer every chat request the queue does not cover with ``fn``
        (a ``Reply``, or a function of the ``RecordedRequest``)."""
        with self._lock:
            self.default_reply = fn

    def reset(self, default: ReplySource | None = None) -> None:
        with self._lock:
            self._queue.clear()
            self._requests.clear()
            self.default_reply = default or Reply()

    def disconnect_all(self) -> None:
        """Drop every open client connection (forces a new TCP+TLS later)."""
        if self._loop:
            def close() -> None:
                with self._lock:
                    for info in self._conns.values():
                        if info.closed_at is None and not info.closed_by:
                            info.closed_by = "server"
                for writer in list(self._writers):
                    writer.close()
            self._loop.call_soon_threadsafe(close)

    # -- inspection --------------------------------------------------------
    @property
    def requests(self) -> list[RecordedRequest]:
        with self._lock:
            return list(self._requests)

    def chat_requests(self) -> list[RecordedRequest]:
        return [r for r in self.requests if r.is_chat]

    def models_requests(self) -> list[RecordedRequest]:
        return [r for r in self.requests if r.method == "GET" and r.path.rstrip("/").endswith("/models")]

    def wait_for(self, predicate: Callable[[list[RecordedRequest]], bool], timeout: float) -> list[RecordedRequest]:
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                snapshot = list(self._requests)
                if predicate(snapshot):
                    return snapshot
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(
                        f"fake LLM: condition not met in {timeout}s; got "
                        f"{[(r.method, r.path) for r in snapshot]}"
                    )
                self._cond.wait(left)

    def wait_chat(self, n: int = 1, timeout: float = 30.0) -> list[RecordedRequest]:
        """Blocking wait (freezes the caller's event loop): in async tests use
        ``await_chat``."""
        reqs = self.wait_for(lambda rs: sum(r.is_chat for r in rs) >= n, timeout)
        return [r for r in reqs if r.is_chat]

    async def await_for(
        self, predicate: Callable[[list[RecordedRequest]], bool], timeout: float
    ) -> list[RecordedRequest]:
        """``wait_for`` that keeps the test's event loop (and Ws reader) running."""
        deadline = time.monotonic() + timeout
        while True:
            snapshot = self.requests
            if predicate(snapshot):
                return snapshot
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"fake LLM: condition not met in {timeout}s; got "
                    f"{[(r.method, r.path) for r in snapshot]}"
                )
            await asyncio.sleep(0.02)

    async def await_chat(self, n: int = 1, timeout: float = 30.0) -> list[RecordedRequest]:
        reqs = await self.await_for(lambda rs: sum(r.is_chat for r in rs) >= n, timeout)
        return [r for r in reqs if r.is_chat]

    # -- upstream connections ------------------------------------------------
    def connections(self) -> list[UpstreamConn]:
        """Every connection seen so far (not cleared by ``reset``), oldest first."""
        with self._lock:
            return [UpstreamConn(**vars(c)) for c in self._conns.values()]

    def open_connections(self) -> int:
        """Connections neither side has closed yet."""
        with self._lock:
            ids = [c.conn_id for c in self._conns.values() if c.closed_at is None]
        return sum(1 for i in ids if not self._client_gone(i))

    def conn_closed(self, conn_id: int) -> bool:
        """True once either side has closed connection ``conn_id``."""
        with self._lock:
            info = self._conns.get(conn_id)
        if info is None:
            return False
        return info.closed_at is not None or self._client_gone(conn_id)

    async def wait_conn_closed(self, conn_id: int, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.conn_closed(conn_id):
                return True
            await asyncio.sleep(0.02)
        return self.conn_closed(conn_id)

    # -- server ------------------------------------------------------------
    def _next_reply(self, request: RecordedRequest) -> Reply:
        with self._lock:
            item = self._queue.pop(0) if self._queue else self.default_reply
        reply = item(request) if callable(item) and not isinstance(item, Reply) else item
        request.reply = reply  # type: ignore[assignment]
        return reply  # type: ignore[return-value]

    def _client_gone(self, conn_id: int) -> bool:
        """The client closed its side (EOF seen by the server's reader)."""
        reader = self._readers.get(conn_id)
        return reader is not None and reader.at_eof()

    async def _wait_unless_gone(self, req: RecordedRequest, seconds: float) -> bool:
        """Sleep ``seconds``; False (and ``req.aborted``) as soon as the client left."""
        deadline = time.monotonic() + seconds
        while True:
            if self._client_gone(req.conn_id):
                req.aborted = True
                return False
            left = deadline - time.monotonic()
            if left <= 0:
                return True
            await asyncio.sleep(min(0.05, left))

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        with self._lock:
            self._conn_seq += 1
            conn_id = self._conn_seq
            info = UpstreamConn(conn_id, time.monotonic())
            self._conns[conn_id] = info
        self._writers.add(writer)
        self._readers[conn_id] = reader
        if task is not None:
            self._tasks.add(task)
        try:
            while True:
                try:
                    head = await reader.readuntil(b"\r\n\r\n")
                except (asyncio.IncompleteReadError, ConnectionError, asyncio.LimitOverrunError):
                    info.closed_by = info.closed_by or "client"
                    return
                lines = head.decode("latin-1").split("\r\n")
                method, path, _ = (lines[0].split(" ", 2) + ["", ""])[:3]
                headers: dict[str, str] = {}
                for line in lines[1:]:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        headers[k.strip().lower()] = v.strip()
                body_bytes = b""
                if "content-length" in headers:
                    body_bytes = await reader.readexactly(int(headers["content-length"]))
                elif headers.get("transfer-encoding", "").lower() == "chunked":
                    body_bytes = await _read_chunked(reader)
                try:
                    body = json.loads(body_bytes) if body_bytes else None
                except ValueError:
                    body = body_bytes.decode("utf-8", "replace")
                record = RecordedRequest(method, path.split("?")[0], headers, body, conn_id, time.monotonic())
                with self._cond:
                    if record.is_memkernel_write:
                        self._memkernel_requests.append(record)
                    else:
                        self._requests.append(record)
                    info.requests += 1
                    info.in_flight = True
                    self._cond.notify_all()
                try:
                    keep = await self._respond(record, writer)
                except (ConnectionError, RuntimeError):
                    record.aborted = True
                    keep = False
                finally:
                    with self._cond:
                        info.in_flight = False
                        if record.ended_at is None:
                            record.ended_at = time.monotonic()
                        self._cond.notify_all()
                if not keep or headers.get("connection", "").lower() == "close":
                    if not info.closed_by:
                        info.closed_by = "client" if reader.at_eof() else "server"
                    return
        except asyncio.CancelledError:
            info.closed_by = info.closed_by or "server"
            raise
        finally:
            self._writers.discard(writer)
            try:
                writer.close()
            except Exception:
                pass
            with self._cond:
                info.closed_at = time.monotonic()
                self._cond.notify_all()
            if task is not None:
                self._tasks.discard(task)

    async def _respond(self, req: RecordedRequest, writer: asyncio.StreamWriter) -> bool:
        if req.method == "GET" and req.path.rstrip("/").endswith("/models"):
            payload = json.dumps({"object": "list", "data": [{"id": self.model, "object": "model"}]}).encode()
            writer.write(_head(200, "application/json", len(payload)) + payload)
            await writer.drain()
            return True
        if req.is_memkernel_write:
            if self.memkernel_handler is not None:
                mk_reply = self.memkernel_handler(req)
                content = mk_reply.text
            else:
                rf = req.body.get("response_format") if isinstance(req.body, dict) else None
                content = '{"ops": []}' if isinstance(rf, dict) else "简洁自然。"
            payload = json.dumps(
                {
                    "id": "chatcmpl-mk",
                    "object": "chat.completion",
                    "model": self.model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                },
                ensure_ascii=False,
            ).encode()
            writer.write(_head(200, "application/json", len(payload)) + payload)
            await writer.drain()
            req.completed = True
            return True
        if not req.is_chat:
            payload = b'{"error":"not found"}'
            writer.write(_head(404, "application/json", len(payload)) + payload)
            await writer.drain()
            return True

        reply = self._next_reply(req)
        if reply.first_delay_s and not await self._wait_unless_gone(req, reply.first_delay_s):
            return False
        if reply.status != 200:
            payload = reply.error_body.encode()
            writer.write(_head(reply.status, "application/json", len(payload)) + payload)
            await writer.drain()
            req.completed = True
            return True

        stream = isinstance(req.body, dict) and bool(req.body.get("stream", False))
        if not stream:
            message: dict[str, Any] = {"role": "assistant", "content": reply.text}
            if reply.tool_calls:
                message["tool_calls"] = [_tool_call_obj(i, c) for i, c in enumerate(reply.tool_calls)]
            payload = json.dumps(
                {
                    "id": "chatcmpl-bb",
                    "object": "chat.completion",
                    "model": self.model,
                    "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if reply.tool_calls else "stop"}],
                },
                ensure_ascii=False,
            ).encode()
            writer.write(_head(200, "application/json", len(payload)) + payload)
            await writer.drain()
            req.completed = True
            return True

        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            b"Cache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n"
            b"Connection: keep-alive\r\n\r\n"
        )
        await writer.drain()
        if reply.hang:
            await self._wait_unless_gone(req, 3600)
            return False
        if reply.stall_after_headers_s and not await self._wait_unless_gone(req, reply.stall_after_headers_s):
            return False

        class _Gone(Exception):
            pass

        def write_chunk(data: bytes) -> None:
            if self._client_gone(req.conn_id):
                raise _Gone
            writer.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")

        async def event(delta: dict[str, Any], finish: str | None = None) -> None:
            chunk = {
                "id": "chatcmpl-bb",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": self.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            write_chunk(("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode())
            await writer.drain()

        try:
            if reply.raw_sse is not None:
                for block in reply.raw_sse:
                    write_chunk(block.encode("utf-8"))
                    await writer.drain()
                    await asyncio.sleep(reply.chunk_delay_s)
                writer.write(b"0\r\n\r\n")
                await writer.drain()
                req.completed = True
                return True
            await event({"role": "assistant", "content": ""})
            for piece in [reply.reasoning[i : i + 4] for i in range(0, len(reply.reasoning), 4)]:
                await event({"reasoning_content": piece})
                await asyncio.sleep(reply.chunk_delay_s)
            for n, piece in enumerate(reply.text_chunks()):
                delay = reply.chunk_delay_s
                if isinstance(piece, tuple):
                    piece, delay = piece
                await event({"content": piece})
                if reply.close_mid_stream and n == 1:
                    writer.close()
                    return False
                await asyncio.sleep(delay)
            for index, call in enumerate(reply.tool_calls):
                obj = _tool_call_obj(index, call)
                args = obj["function"]["arguments"]
                await event({"tool_calls": [{"index": index, "id": obj["id"], "type": "function",
                                             "function": {"name": obj["function"]["name"], "arguments": ""}}]})
                for i in range(0, len(args), 8):
                    await event({"tool_calls": [{"index": index, "function": {"arguments": args[i : i + 8]}}]})
            await event({}, "tool_calls" if reply.tool_calls else "stop")
            write_chunk(b"data: [DONE]\n\n")
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        except (_Gone, ConnectionError, RuntimeError):
            req.aborted = True
            return False
        req.completed = True
        return True


def _tool_call_obj(index: int, call: ToolCallSpec) -> dict[str, Any]:
    args = call.arguments if isinstance(call.arguments, str) else json.dumps(call.arguments, ensure_ascii=False)
    return {
        "id": call.call_id or f"call_bb_{index}",
        "type": "function",
        "function": {"name": call.name, "arguments": args},
    }


def _head(status: int, ctype: str, length: int) -> bytes:
    reason = {200: "OK", 404: "Not Found", 429: "Too Many Requests", 500: "Internal Server Error",
              502: "Bad Gateway", 503: "Service Unavailable"}.get(status, "Error")
    return (
        f"HTTP/1.1 {status} {reason}\r\nContent-Type: {ctype}\r\n"
        f"Content-Length: {length}\r\nConnection: keep-alive\r\n\r\n"
    ).encode()


async def _read_chunked(reader: asyncio.StreamReader) -> bytes:
    out = bytearray()
    while True:
        size = int((await reader.readuntil(b"\r\n")).strip(), 16)
        if size == 0:
            await reader.readuntil(b"\r\n")
            return bytes(out)
        out += await reader.readexactly(size)
        await reader.readexactly(2)


# ---------------------------------------------------------------------------
# Fault injection: a TTS worker that fails
# ---------------------------------------------------------------------------


class FailingTTS:
    """A TTS worker that reports healthy but fails every synthesis (HTTP 500).

    Injected through ``ECHOBRIDGE_TTS_URL``: GET (``/health``) answers 200 with
    an empty body like vLLM, every POST answers 500.  A target that does not
    route TTS through that URL (an in-process engine) cannot be faulted this
    way; tests must check that the fault took effect and skip otherwise.
    """

    def __init__(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        outer = self
        self.synth_requests = 0

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                outer.synth_requests += 1
                body = b'{"error":{"message":"bb: synthesis disabled","type":"server_error"}}'
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, name="failing-tts", daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


# ---------------------------------------------------------------------------
# Fault injection: an ASR worker that hears nothing
# ---------------------------------------------------------------------------


class EmptyASR:
    """An ASR worker that reports healthy and returns an EMPTY transcript for
    every request (PLAN §4.6 #1: an empty ASR result must end in
    transcription.failed, never completed).

    Injected through ``ECHOBRIDGE_ASR_URL``.  It answers both worker APIs the
    Python gateway can be configured for:

    * vLLM (``ECHOBRIDGE_ASR_BACKEND=vllm``, the deployment): ``GET /health``
      -> 200 with an empty body (the /readyz probe reads only the status) and
      ``POST /v1/audio/transcriptions`` (multipart WAV upload, fields
      ``model``/``response_format=json``/...) -> ``{"text": ""}``;
    * the qwen3 worker (``ECHOBRIDGE_ASR_BACKEND=qwen3``): ``GET /healthz``
      -> ``{"ok": true}`` and ``POST /v1/transcribe`` (raw PCM body)
      -> ``{"text": "", "language": "", "latency_ms": 0}``.

    Any other GET answers 200 with an empty body, any other POST an empty
    transcript.  ``transcribe_requests`` counts POSTs.  The gateway also
    transcribes a silent warm-up clip at startup, so read the counter before
    the utterance and compare after it.

    A target that does not route ASR through that URL (an in-process engine)
    cannot be faulted this way: tests must check that the fault took effect
    (``transcribe_requests`` grew during the turn) and skip otherwise.
    """

    def __init__(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        outer = self
        self._lock = threading.Lock()
        self.transcribe_requests = 0
        self.requests: list[tuple[str, str]] = []  # (method, path)

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def _record(self) -> str:
                path = self.path.split("?")[0]
                with outer._lock:
                    outer.requests.append((self.command, path))
                return path

            def _send_json(self, obj: Any) -> None:
                body = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _drain_body(self) -> None:
                if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
                    while True:
                        size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                        if size == 0:
                            while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                                pass
                            return
                        self.rfile.read(size)
                        self.rfile.readline()
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)

            def do_GET(self) -> None:
                path = self._record()
                if path.rstrip("/") == "/healthz":
                    self._send_json({"ok": True})
                    return
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                path = self._record()
                self._drain_body()
                with outer._lock:
                    outer.transcribe_requests += 1
                if path.rstrip("/").endswith("/v1/transcribe"):
                    self._send_json({"text": "", "language": "", "latency_ms": 0.0})
                else:
                    self._send_json({"text": ""})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, name="empty-asr", daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


# ---------------------------------------------------------------------------
# Gateway process
# ---------------------------------------------------------------------------


def read_env_file(path: str | Path) -> dict[str, str]:
    env: dict[str, str] = {}
    p = Path(os.path.expanduser(str(path)))
    if not p.exists():
        return env
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        env[key.strip()] = value
    return env


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


BB_TOKEN = "bb-token-0123456789"

# For every httpx call to the gateway.  It is plain HTTP on the loopback; without these, httpx loads the CA bundle
# for each new client, which takes 0.5-0.7 s on Windows and blocks the event loop.
PLAIN_HTTP: dict[str, Any] = {"verify": False, "trust_env": False}


# Starting a gateway takes about 9 s, so tests that each need one setting which does not concern the others share a
# gateway that has them all.  Mark such a test ``@pytest.mark.xdist_group("mixed")``, with ``last=True`` for the
# second one.
MIXED_SETTINGS = {
    "ECHOBRIDGE_ASR_HOTWORDS": "",  # test_audio_asr: only the session can set hotwords
    "ECHOBRIDGE_TOOL_TIMEOUT_S": "2.0",  # test_tools
    "ECHOBRIDGE_LLM_SPECULATIVE": "0",  # test_response: one LLM request per turn
    "ECHOBRIDGE_WS_PING_INTERVAL_S": "20",  # test_handshake_session: as deployed
}
MIXED_SETTINGS_2 = {
    "ECHOBRIDGE_ASR_HOTWORDS": "溟月|小鲸鱼",  # test_audio_asr: the session clears them
    "ECHOBRIDGE_FULL_DUPLEX": "1",  # test_cancel_duplex_stop
}  # test_handshake_session shuts this gateway down


PING_INTERVAL_S = 5  # the default of 20 s would make the keep-alive tests wait for minutes


class Gateway:
    """Start the gateway under test as a child process and wait for /readyz."""

    def __init__(self, fake_llm: FakeLLM, overrides: dict[str, str] | None = None, port: int | None = None):
        self.fake_llm = fake_llm
        self.port = port or int(os.environ.get("ECHOBRIDGE_BB_PORT", "0")) or free_port()
        self.overrides = dict(overrides or {})
        self.proc: subprocess.Popen | None = None
        self.log_path = ROOT / "var" / "blackbox" / f"gateway-{self.port}-{int(time.time())}.log"
        self.token = BB_TOKEN
        self.ready_by = ""  # "readyz" or "healthz" once start() returned

    def ws_url_for(self, path: str = "/echobridge/ws", query: str = "") -> str:
        return f"ws://127.0.0.1:{self.port}{path}" + (f"?{query}" if query else "")

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/echobridge/ws"

    def env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(read_env_file(os.environ.get("ECHOBRIDGE_BB_ENV_FILE", "~/.config/echobridge/echobridge.env")))
        env.update(
            {
                "ECHOBRIDGE_BIND": "127.0.0.1",
                "ECHOBRIDGE_PORT": str(self.port),
                "ECHOBRIDGE_DEV": "0",
                "ECHOBRIDGE_TOKEN": self.token,
                "ECHOBRIDGE_LLM_BACKEND": "deepseek",
                "ECHOBRIDGE_LLM_URL": self.fake_llm.chat_url,
                "ECHOBRIDGE_LLM_API_KEY": "bb-llm-key",
                "ECHOBRIDGE_LLM_MODEL": self.fake_llm.model,
                # Backchannel is being removed (Phase 9 stage 3); the frozen
                # contract is "never emitted".
                "ECHOBRIDGE_BACKCHANNEL_ENABLED": "0",
                # Pre-emptive phrase (Phase 9 stage 4, D2): off for the 241 frozen
                # tests; test_preempt.py overrides to 1, and ECHOBRIDGE_BB_PREEMPT=1
                # runs the frozen suite diagnostically.
                "ECHOBRIDGE_PREEMPT": os.environ.get("ECHOBRIDGE_BB_PREEMPT", "0"),
                # The deployment env file names the user's real memory store: never touch it.  Memory is empty on
                # every connection; test_memory.py turns this off and brings its own store.
                "ECHOBRIDGE_MEMKERNEL_EPHEMERAL": "1",
                # "0" in a parallel run (conftest.py), else as deployed.
                "ECHOBRIDGE_MEMKERNEL_GPU": os.environ.get("ECHOBRIDGE_BB_MEMKERNEL_GPU", "1"),
                "ECHOBRIDGE_MEMKERNEL_STORE_PATH": str(self.log_path.with_suffix(".npz")),
                "ECHOBRIDGE_MEMKERNEL_AUDIT_PATH": str(self.log_path.with_suffix(".audit.jsonl")),
                "ECHOBRIDGE_WS_PING_INTERVAL_S": str(PING_INTERVAL_S),
                "ECHOBRIDGE_ENABLE_PROBE": "0",
                "ECHOBRIDGE_LOG_LEVEL": "INFO",
                "PYTHONUNBUFFERED": "1",
            }
        )
        env.update(self.overrides)
        return env

    def command(self) -> list[str]:
        cmd = os.environ.get("ECHOBRIDGE_BB_CMD", "").strip()
        if cmd:
            parts = shlex.split(cmd, posix=(os.name != "nt"))
            if parts:
                parts[0] = os.path.expanduser(parts[0])
            return parts
        if os.name == "nt":
            return [str(ROOT / "build" / "win" / "echobridge-server.exe")]
        return [str(Path.home() / "build/echobridge/echobridge-server")]

    def start(self, timeout: float | None = None, wait: str = "readyz") -> "Gateway":
        """Start the process and wait until ``/<wait>`` answers 200.

        ``wait="healthz"`` returns as soon as the gateway serves HTTP, even if
        a model never becomes ready (for not-ready /readyz contracts).
        """
        if wait not in ("readyz", "healthz"):
            raise ValueError(f"wait must be 'readyz' or 'healthz', not {wait!r}")
        timeout = timeout or float(os.environ.get("ECHOBRIDGE_BB_READY_TIMEOUT_S", "600"))
        env = self.env()
        if not os.environ.get("ECHOBRIDGE_BB_CMD", "").strip():
            # Default target: the Python gateway from this checkout.
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH", "")]))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = open(self.log_path, "wb")
        popen_kw: dict[str, Any] = {
            "cwd": str(ROOT),
            "env": env,
            "stdout": self._log_fh,
            "stderr": subprocess.STDOUT,
        }
        if os.name == "nt":
            popen_kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kw["start_new_session"] = True
        self.proc = subprocess.Popen(self.command(), **popen_kw)
        try:
            self.wait_ready(wait, timeout)
        except TimeoutError:
            self.stop()
            raise
        return self

    def wait_ready(self, wait: str = "readyz", timeout: float = 600.0) -> None:
        """Poll ``/<wait>`` until it answers 200 (the process must be running)."""
        assert self.proc is not None
        deadline = time.monotonic() + timeout
        last = ""
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"gateway exited with {self.proc.returncode}; log {self.log_path}")
            try:
                r = httpx.get(f"{self.base_url}/{wait}", timeout=3, **PLAIN_HTTP)
                last = f"{r.status_code} {r.text[:200]}"
                if r.status_code == 200:
                    self.ready_by = wait
                    return
            except httpx.HTTPError as exc:
                last = repr(exc)
            time.sleep(0.1)
        raise TimeoutError(f"gateway /{wait} not 200 in {timeout}s: {last}; log {self.log_path}")

    def stop(self) -> int | None:
        rc = None
        try:
            if not self.proc or self.proc.poll() is not None:
                rc = self.proc.returncode if self.proc else None
            elif self.ready_by == "healthz":
                # Still loading its models, which a graceful stop waits for.
                self.proc.kill()
                rc = self.proc.wait(10)
            elif os.name == "nt":
                try:
                    self.proc.send_signal(signal.CTRL_BREAK_EVENT)
                    rc = self.proc.wait(25)
                except (OSError, subprocess.TimeoutExpired):
                    self.proc.kill()
                    rc = self.proc.wait(10)
            else:
                try:
                    os.killpg(self.proc.pid, signal.SIGINT)
                    rc = self.proc.wait(25)
                except subprocess.TimeoutExpired:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                    rc = self.proc.wait(10)
        finally:
            fh = getattr(self, "_log_fh", None)
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass
                self._log_fh = None
        return rc

    def get(self, path: str, **kw: Any) -> httpx.Response:
        return httpx.get(self.base_url + path, timeout=kw.pop("timeout", 10), **PLAIN_HTTP, **kw)

    def fault_inject(self) -> str | None:
        """The test-only fault the target reports in ``/healthz`` (the C++
        server's ``ECHOBRIDGE_FAULT_INJECT``); None when it reports none (the
        Python gateway has no such field and uses the worker stubs)."""
        return self.get("/healthz", timeout=3).json().get("fault_inject") or None

    def log_text(self) -> str:
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""


# ---------------------------------------------------------------------------
# Audio fixtures
# ---------------------------------------------------------------------------

AUDIO_DIR = Path(os.environ.get("ECHOBRIDGE_BB_AUDIO_DIR", str(ROOT / "var")))


def load_pcm16k(name: str, max_ms: int | None = None) -> bytes:
    """Load a mono PCM16 WAV and return 16 kHz PCM16 bytes (linear resample)."""
    path = AUDIO_DIR / name
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if width != 2:
        raise ValueError(f"{path}: expected PCM16")
    import array

    samples = array.array("h", frames)
    if channels > 1:
        samples = array.array("h", samples[::channels])
    if rate != 16000:
        ratio = rate / 16000
        n = int(len(samples) / ratio)
        out = array.array("h", [0]) * n
        for i in range(n):
            x = i * ratio
            j = int(x)
            f = x - j
            a = samples[j]
            b = samples[j + 1] if j + 1 < len(samples) else a
            out[i] = int(a + (b - a) * f)
        samples = out
    if max_ms is not None:
        samples = samples[: 16 * max_ms]
    return samples.tobytes()


def silence(ms: int) -> bytes:
    return b"\x00\x00" * (16 * ms)


def tone(ms: int, freq: float = 440.0, amp: float = 0.3) -> bytes:
    import array
    import math

    n = 16 * ms
    return array.array("h", (int(amp * 32767 * math.sin(2 * math.pi * freq * i / 16000)) for i in range(n))).tobytes()


# ---------------------------------------------------------------------------
# WebSocket client
# ---------------------------------------------------------------------------


@dataclass
class Event:
    t: float
    data: dict[str, Any]

    @property
    def type(self) -> str:
        return str(self.data.get("type", ""))


_DEFAULT: Any = object()  # "argument not given" sentinel


class Ws:
    """Record every downstream event with a monotonic timestamp."""

    speed: float = 1.0  # of say(); set per test by conftest

    def __init__(self, conn: Any):
        self.conn = conn
        self.events: list[Event] = []
        self.raw_frames: list[Any] = []
        self.closed: asyncio.Event = asyncio.Event()
        self.close_code: int | None = None
        self.close_reason: str = ""
        self._changed = asyncio.Condition()
        self._reader = asyncio.create_task(self._read())

    @classmethod
    async def connect(
        cls,
        gw: Gateway,
        *,
        token: str | None = None,
        auth: str = "bearer",
        subprotocols: Iterable[str] | None = None,
        headers: dict[str, str] | None = None,
        path: str = "/echobridge/ws",
        query: str = "",
        compression: str | None = "deflate",
        open_timeout: float = 30.0,
    ) -> "Ws":
        """``auth``: "bearer" (Authorization header), "subprotocol"
        (``token.<token>``) or "none".  ``query`` is appended as ``?query``
        (e.g. ``device_id=x``); ``compression=None`` offers no
        permessage-deflate.  ``open_timeout`` is generous on purpose (the
        test host swaps to an HDD-backed disk); tests that freeze a connect
        budget measure it themselves."""
        token = gw.token if token is None else token
        hdrs = dict(headers or {})
        protos = list(subprotocols or [])
        if auth == "bearer" and token:
            hdrs["Authorization"] = f"Bearer {token}"
        elif auth == "subprotocol" and token:
            protos.append(f"token.{token}")
        conn = await websockets.connect(
            gw.ws_url_for(path, query),
            additional_headers=hdrs or None,
            subprotocols=protos or None,
            max_size=None,
            open_timeout=open_timeout,
            ping_interval=None,
            compression=compression,
        )
        return cls(conn)

    async def _read(self) -> None:
        try:
            async for frame in self.conn:
                self.raw_frames.append(frame)
                try:
                    data = json.loads(frame)
                except (TypeError, ValueError):
                    data = {"type": "__non_json__", "frame": frame}
                async with self._changed:
                    self.events.append(Event(time.monotonic(), data))
                    self._changed.notify_all()
        except websockets.ConnectionClosed:
            pass
        finally:
            self.close_code = self.conn.close_code
            self.close_reason = self.conn.close_reason or ""
            self.closed.set()
            async with self._changed:
                self._changed.notify_all()

    # -- sending -----------------------------------------------------------
    async def send(self, event: dict[str, Any]) -> float:
        await self.conn.send(json.dumps(event, ensure_ascii=False))
        return time.monotonic()

    async def send_raw(self, frame: str | bytes) -> None:
        await self.conn.send(frame)

    async def session_create(
        self,
        *,
        extension: Any = _DEFAULT,
        wait_updated: bool = True,
        updated_timeout: float = 0.5,
        **session: Any,
    ) -> dict[str, Any]:
        """Send session.create (the app's shape) and return session.created.

        ``session`` fields update ``default_session()``.  ``extension``
        replaces the event-level extension (``None`` leaves it out).  With
        ``wait_updated`` it also waits up to ``updated_timeout`` seconds after
        session.created for a session.updated (only events after the send
        count), so a later ``index()`` snapshot does not race with it.  The
        contract lets a target omit session.updated: if none comes, it
        returns anyway.
        """
        body = default_session()
        body.update(session)
        event: dict[str, Any] = {"type": "session.create", "event_id": "bb_create", "session": body}
        if extension is _DEFAULT:
            event["extension"] = default_extension()
        elif extension is not None:
            event["extension"] = extension
        n = self.index()
        await self.send(event)
        created = await self.wait_for("session.created", timeout=20, after=n)
        if wait_updated:
            # session.updated is optional (docs/PLAN.md §4.3 "可不发"): give it
            # a short grace period and go on without it.
            try:
                await self.wait_for("session.updated", timeout=updated_timeout, after=n)
            except TimeoutError:
                pass
        return created.data

    async def greet(self, text: str, *, speech_id: str | None = None, timeout: float = 45) -> str:
        """Commit a TTS-only response (speech_text_buffer.commit) and return
        its response_id once its audio has started."""
        n = self.index()
        event: dict[str, Any] = {"type": "speech_text_buffer.commit", "text": text}
        if speech_id is not None:
            event["speech_id"] = speech_id
        await self.send(event)
        started = await self.wait_for("response.output_audio.started", after=n, timeout=timeout)
        rid = started.data.get("response_id")
        assert isinstance(rid, str) and rid, started.data
        return rid

    async def append_pcm(
        self,
        pcm: bytes,
        *,
        realtime: bool = True,
        speed: float = 1.0,
        frame_ms: int = 20,
        times: list[float] | None = None,
    ) -> float:
        """Send PCM16 16 kHz in 20 ms frames; returns the send time of the last
        frame.  ``times`` (if given) receives the send time of every frame.
        ``speed`` > 1 sends faster than real time."""
        step = 32 * frame_ms
        t_last = time.monotonic()
        start = time.monotonic()
        for i, off in enumerate(range(0, len(pcm), step)):
            chunk = pcm[off : off + step]
            await self.send({"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode()})
            t_last = time.monotonic()
            if times is not None:
                times.append(t_last)
            if realtime:
                target = start + (i + 1) * frame_ms / 1000 / speed
                delay = target - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
        return t_last

    async def say(self, pcm: bytes, tail_silence_ms: int = 900, *, times: list[float] | None = None) -> float:
        """Speak an utterance followed by silence; returns the last speech-frame
        time.  ``times`` receives the send time of every speech frame.  Sent at
        ``speed`` (class attribute, see conftest's ``realtime`` marker) unless
        an answer is in progress: the gateway's VAD counts audio, not
        wall-clock time, but talking over an answer takes as long as it takes."""
        speed = 1.0 if self.answering() else self.speed
        t = await self.append_pcm(pcm, times=times, speed=speed)
        await self.append_pcm(silence(tail_silence_ms), speed=speed)
        return t

    def answering(self) -> bool:
        """Some response has begun and not ended."""
        for e in reversed(self.events):
            if e.type in ("response.done", "response.canceled"):
                return False
            if e.type.startswith("response."):
                return True
        return False

    # -- receiving ---------------------------------------------------------
    def of_type(self, type_: str) -> list[Event]:
        return [e for e in self.events if e.type == type_]

    def types(self) -> list[str]:
        return [e.type for e in self.events]

    async def wait_for(
        self,
        type_: str | tuple[str, ...],
        *,
        timeout: float = 30,
        after: int = 0,
        where: Callable[[dict[str, Any]], bool] | None = None,
    ) -> Event:
        """Wait for the first event of ``type_`` at index >= ``after``."""
        types = (type_,) if isinstance(type_, str) else type_
        deadline = time.monotonic() + timeout
        async with self._changed:
            while True:
                for e in self.events[after:]:
                    if e.type in types and (where is None or where(e.data)):
                        return e
                if self.closed.is_set():
                    raise ConnectionError(f"socket closed ({self.close_code}) waiting for {types}; saw {self.types()[-20:]}")
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"no {types} within {timeout}s; saw {self.types()[-30:]}")
                try:
                    await asyncio.wait_for(self._changed.wait(), left)
                except asyncio.TimeoutError:
                    pass

    async def wait_done(self, *, timeout: float = 60, after: int = 0) -> Event:
        return await self.wait_for(("response.done", "response.canceled"), timeout=timeout, after=after)

    async def quiet(self, seconds: float) -> list[Event]:
        """Wait and return the events that arrived meanwhile."""
        n = len(self.events)
        await asyncio.sleep(seconds)
        return self.events[n:]

    def index(self) -> int:
        return len(self.events)

    async def close(self) -> None:
        try:
            await self.conn.close()
        finally:
            self._reader.cancel()


def default_extension() -> dict[str, Any]:
    """The event-level ``extension`` the Android app sends with session.create."""
    return {"asr": {"extra": {}}, "tts": {"extra": {}},
            "dialog": {"extra": {"enable_loudness_norm": True}}}


def default_session() -> dict[str, Any]:
    return {
        "model": "1.2.6.1",
        "instructions": "",
        "audio": {
            "input": {"format": {"type": "pcm", "rate": 16000}},
            "output": {"format": {"type": "pcm_s16le", "rate": 24000}, "voice": "mingyue_v1"},
        },
        "tools": [],
    }


def audio_bytes(events: list[Event]) -> int:
    return sum(len(base64.b64decode(e.data.get("delta", ""))) for e in events if e.type == "response.output_audio.delta")


def response_events(ws: Ws, response_id: str) -> list[Event]:
    return [e for e in ws.events if e.data.get("response_id") == response_id]


# ---------------------------------------------------------------------------
# Output checks: event envelope and audio sanity
# ---------------------------------------------------------------------------


def check_envelope(raw_frames: Iterable[Any]) -> list[dict[str, Any]]:
    """Assert the downstream envelope over a connection's ``Ws.raw_frames``:
    every frame is a text frame holding a JSON object with a non-empty string
    ``type`` and a non-empty string ``event_id`` that is unique within the
    connection.  Returns the decoded objects in order."""
    frames = list(raw_frames)
    assert frames, "no downstream frames"
    datas: list[dict[str, Any]] = []
    for i, frame in enumerate(frames):
        assert isinstance(frame, str), f"frame {i} is not a text frame: {frame[:60]!r}"
        try:
            data = json.loads(frame)
        except ValueError as exc:
            raise AssertionError(f"frame {i} is not JSON: {frame[:120]!r}") from exc
        assert isinstance(data, dict), f"frame {i} is not a JSON object: {frame[:120]!r}"
        assert isinstance(data.get("type"), str) and data["type"], f"frame {i} has no type: {frame[:120]!r}"
        datas.append(data)
    bad = [(i, d["type"], d.get("event_id")) for i, d in enumerate(datas)
           if not (isinstance(d.get("event_id"), str) and d["event_id"])]
    assert not bad, f"frames without a non-empty string event_id: {bad[:10]}"
    seen: dict[str, int] = {}
    for d in datas:
        seen[d["event_id"]] = seen.get(d["event_id"], 0) + 1
    dups = sorted(k for k, c in seen.items() if c > 1)
    assert not dups, f"duplicate event_id within the connection: {dups[:10]}"
    return datas


# Audio sanity bounds.  Calibrated 2026-12-18 on the Python gateway with the
# vLLM Qwen3-TTS-12Hz-0.6B-Base worker, voice mingyue_v1: 15 greeting texts
# (1-54 units) and 5 LLM replies to a voice turn.  Measured:
#   whole-clip RMS 1330-2874; exactly-zero samples 5-35 %;
#   speech span 0.16-0.27 s per unit for CJK-only text, up to 0.35 with
#   ASCII runs ("明天北京晴，25度。", "OK，没问题。");
#   edge silence (leading + trailing) 0.24-1.36 s.
# Whole-clip duration per unit is useless for short text ("嗯。" is 1.28 s,
# 0.99 s of it leading silence), hence the span plus an edge-silence cap.
SPEECH_RMS_MIN = 300.0
SPEECH_ZERO_FRACTION_MAX = 0.90
SPEECH_S_PER_UNIT_MIN = 0.12
SPEECH_S_PER_UNIT_MAX = 0.45
SPEECH_SPAN_SLACK_S = 0.15  # widens both span bounds, for 1-3 unit texts
SPEECH_EDGE_SILENCE_MAX_S = 2.5
SPEECH_FRAME_S = 0.020
# A frame is voiced when its RMS reaches this share of the loudest frame's
# RMS (and at least SPEECH_FRAME_RMS_FLOOR), so the span does not depend on
# the output gain or on a faint noise floor.
SPEECH_FRAME_REL_ON = 0.05
SPEECH_FRAME_RMS_FLOOR = 100.0

_CJK_RANGES = (
    (0x3040, 0x30FF),  # kana
    (0x3400, 0x4DBF),  # CJK ext. A
    (0x4E00, 0x9FFF),  # CJK unified ideographs
    (0xAC00, 0xD7AF),  # hangul syllables
    (0xF900, 0xFAFF),  # CJK compatibility ideographs
    (0x20000, 0x3FFFF),  # CJK ext. B and later
)


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _CJK_RANGES)


def speech_units(text: str) -> int:
    """Spoken units of ``text`` for duration bounds: one per CJK character,
    one per run of ASCII letters/digits (full-width forms count as ASCII);
    punctuation, spaces and anything else count zero."""
    import unicodedata

    units = 0
    in_run = False
    for ch in unicodedata.normalize("NFKC", text):
        if ch.isascii() and ch.isalnum():
            if not in_run:
                units += 1
            in_run = True
            continue
        in_run = False
        if _is_cjk(ch):
            units += 1
    return units


@dataclass
class AudioStats:
    samples: int
    duration_s: float
    rms: float  # over the whole clip
    zero_fraction: float  # share of samples that are exactly 0
    speech_s: float  # first to last voiced 20 ms frame, internal pauses included
    edge_silence_s: float  # duration_s - speech_s (leading + trailing)
    units: int = 0  # speech_units(text) when a text was given
    s_per_unit: float | None = None  # speech_s / units


def audio_stats(pcm: bytes, sample_rate: int = 24000, text: str | None = None) -> AudioStats:
    """Duration, RMS, zero-sample share and speech span of s16le mono ``pcm``."""
    import array
    import sys

    if len(pcm) % 2:
        raise AssertionError(f"PCM16 byte count {len(pcm)} is odd")
    samples = array.array("h")
    samples.frombytes(pcm)
    if sys.byteorder == "big":
        samples.byteswap()
    n = len(samples)
    duration = n / sample_rate
    step = max(1, int(sample_rate * SPEECH_FRAME_S))
    frame_rms: list[float] = []
    total = 0
    for off in range(0, n, step):
        energy = sum(s * s for s in samples[off : off + step])
        total += energy
        frame_rms.append((energy / min(step, n - off)) ** 0.5)
    rms = (total / n) ** 0.5 if n else 0.0
    zeros = samples.count(0) / n if n else 1.0
    speech = 0.0
    if frame_rms:
        on = max(SPEECH_FRAME_RMS_FLOOR, SPEECH_FRAME_REL_ON * max(frame_rms))
        voiced = [i for i, r in enumerate(frame_rms) if r >= on]
        if voiced:
            first, last = voiced[0], voiced[-1]
            speech = (min(n, (last + 1) * step) - first * step) / sample_rate
    units = speech_units(text) if text is not None else 0
    per_unit = speech / units if units else None
    return AudioStats(n, duration, rms, zeros, speech, duration - speech, units, per_unit)


def assert_speech_like(pcm: bytes, text: str | None = None, sample_rate: int = 24000) -> AudioStats:
    """Assert that output audio (s16le mono) looks like speech, not silence,
    a zero-filled stream or a clip of the wrong length.

    * RMS over the whole clip >= ``SPEECH_RMS_MIN``;
    * fewer than ``SPEECH_ZERO_FRACTION_MAX`` of the samples are exactly 0;
    * with ``text`` (the whole text the clip speaks):
      - the speech span (first to last voiced 20 ms frame) lies within
        ``SPEECH_S_PER_UNIT_MIN`` .. ``SPEECH_S_PER_UNIT_MAX`` seconds per
        ``speech_units(text)`` (one per CJK character, one per ASCII word or
        number), widened by ``SPEECH_SPAN_SLACK_S`` on both sides;
      - leading plus trailing silence is at most ``SPEECH_EDGE_SILENCE_MAX_S``.
      The bounds are meant for CJK text; a long English word or a number
      read digit by digit is several syllables but one unit.

    Catches silence, zero-filled or truncated audio and audio of another
    text glued on (e.g. a canceled answer leaking into the next one); it
    does not check what is said.  Returns the measured ``AudioStats``.
    """
    stats = audio_stats(pcm, sample_rate, text)
    where = (f"{stats.duration_s:.2f} s, speech {stats.speech_s:.2f} s, rms {stats.rms:.0f}, "
             f"zeros {stats.zero_fraction:.0%}"
             + (f", {stats.units} units for {text!r}" if text is not None else ""))
    assert stats.samples > 0, "no audio"
    assert stats.rms >= SPEECH_RMS_MIN, f"audio too quiet to be speech ({where})"
    assert stats.zero_fraction < SPEECH_ZERO_FRACTION_MAX, f"audio is mostly zero samples ({where})"
    if text is not None:
        assert stats.units > 0, f"text {text!r} has no speakable units"
        lo = SPEECH_S_PER_UNIT_MIN * stats.units - SPEECH_SPAN_SLACK_S
        hi = SPEECH_S_PER_UNIT_MAX * stats.units + SPEECH_SPAN_SLACK_S
        assert lo <= stats.speech_s <= hi, f"speech span outside {lo:.2f}..{hi:.2f} s ({where})"
        assert stats.edge_silence_s <= SPEECH_EDGE_SILENCE_MAX_S, (
            f"more than {SPEECH_EDGE_SILENCE_MAX_S} s of leading/trailing silence ({where})"
        )
    return stats
