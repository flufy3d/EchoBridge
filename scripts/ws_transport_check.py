#!/usr/bin/env python3
"""PHASE9 Phase 3: WebSocket transport checks against a manually started C++ gateway.

Plan v3 §3.3 (ws_transport_check.py), §9 step 2, risks R2 and R9; interfaces §6.6 (kReadTimeoutS = 20,
§12 F1) and §11 item 11 (the supersede case).  Every case drives the real server over a raw RFC 6455 client
(it decides itself whether to answer pings and Close frames, and can stop reading at the TCP level) or the
black-box harness's ``Ws``, and reads the server's per-start log for the server-side times.

  d   a second device gets close 1013 "busy" with no events: d1 a client that answers the Close, d2 one that
      does not (the handler then waits CPPHTTPLIB_WEBSOCKET_CLOSE_TIMEOUT_SECOND = 5 s for it)
  e1  supersede of a same-device client that has stopped reading (idle): the new session starts at once and
      the old handler exits within kReadTimeoutS (20 s) + 0.1 s of the supersede (gateway log)
  e2  the same with the old client stopped 2 s into a greeting (small SO_RCVBUF; on loopback the server's send
      buffer still takes all of it, so no write blocks: see e3)
  b1  a client that keeps reading but never answers pings: close 1001 "pong timeout" at 40-45 s, slot freed
  b2  a client that stops reading right after session.created: slot freed at 40-45 s
  b3  a client that stops reading mid-greeting (small SO_RCVBUF): slot freed at 40-45 s
  e3  supersede while the server's writes to a stalled client block (a ~1 min greeting fills the loopback send
      buffer; Send-Q watched with ss): the new session waits ≤ one write timeout (5 s), §2.4 / R12
  b4  the same stall without a supersede: when the slot is released (Py: ≈ 40 s after the stall)
  a   a client that answers pings stays connected for --idle-s (default 330 s, past the 300 s backstop)
  c   SIGINT with that live session: session.closed{shutdown}, then close 1012; exit code and times
  f   SIGINT while a turn runs (fake LLM streaming + TTS playing): exit code 0, time to exit, engine teardown
      (one server start per --reps)
  g   SIGINT during a cold model load: the model files' page cache is dropped without root
      (posix_fadvise DONTNEED, residency checked with mincore), g0 = cold load to ready, g1 = SIGINT during
      the ASR load, g2 = SIGINT during the TTS load; the page cache is re-warmed afterwards

d, e1-e3, b1-b4, a and c share one server, started and stopped with ``scripts/phase9_gateway.sh start/stop``
(env file + test overrides: a test token, the harness's FakeLLM).  f starts it again per rep.  g starts the
server itself (it needs to be the parent to get the exit code while the start script still polls /readyz).
This process makes itself a child subreaper, so a server started by ``phase9_gateway.sh start`` is reparented
to it when the start script exits: its exit code is collected here with waitpid().

GPU rule: run under the shared GPU lock held on an inherited fd (LOCK_FD, e.g. 8), with LOCK pointing to a
private inner lock file for phase9_gateway.sh start, as var/bench/phase9/p3_int/transport_run.sh does.  The lock
fd is passed to every server, so a server never outlives the lock.  Never starts the Python gateway.  Nothing
from the env file is printed: the token and the LLM key are overridden with test values, and logs are checked
for the deployment values by count only.

  LOCK_FD=8 LOCK=~/work/p3/transport-inner.lock RUN=~/work/p3/transport PORT=18933 \\
      python scripts/ws_transport_check.py --cases d,e1,e2,b1,b2,b3,a,c --out DIR
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import ctypes
import datetime as dt
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

from tests.blackbox.harness import (  # noqa: E402
    FakeLLM, Reply, Ws, default_extension, default_session, load_pcm16k, read_env_file,
)

GW_SH = ROOT / "scripts" / "phase9_gateway.sh"
TOKEN = "ws-transport-check-token"  # test token: overrides the deployment one
OFFSET = time.time() - time.monotonic()  # wall = monotonic + OFFSET (server logs carry wall-clock times)
AUDIO_STARTED = "response.output_audio.started"
AUDIO_DELTA = "response.output_audio.delta"
TEXT_DELTA = "response.output_text.delta"
COMPLETED = "conversation.item.input_audio_transcription.completed"
LONG_GREETING = (
    "从前有一座山，山上有一座庙，庙里住着一个老和尚和一个小和尚。"
    "每天傍晚，老和尚都会坐在门口，给小和尚讲一个很长很长的故事。"
)
LONG_ANSWER = "这是一段很长的回答，用来保证取消的时候回复还在进行当中。" * 4
SMALL_RCVBUF = 4096  # the kernel doubles it: an ~8 KiB receive window


def wall(mono: float | None) -> float | None:
    return None if mono is None else mono + OFFSET


def r1(x: float | None) -> float | None:
    return None if x is None else round(x, 1)


def r3(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


def log(msg: str) -> None:
    print(f"[{dt.datetime.now().strftime('%H:%M:%S.%f')[:-3]}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------
# Raw RFC 6455 client
# ---------------------------------------------------------------------------------------------------------

class Raw:
    """Records every frame with its monotonic arrival time.  Answers pings and the server's Close only while
    ``answer_pings`` / ``echo_close`` are set; ``pause()`` also stops reading the socket (TCP window fills)."""

    def __init__(self, name: str, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, status: int,
                 head: bytes, t_open: float, answer_pings: bool, echo_close: bool):
        self.name = name
        self.reader = reader
        self.writer = writer
        self.status = status
        self.head = head
        self.t_open = t_open
        self.answer_pings = answer_pings
        self.echo_close = echo_close
        self.frames: list[dict[str, Any]] = []
        self.eof_t: float | None = None
        self.err = ""
        self.close_sent = False
        self.paused_t: float | None = None
        self.last_sent_t: float | None = None
        self._changed = asyncio.Event()
        self._task = asyncio.create_task(self._loop()) if status == 101 else None

    @classmethod
    async def connect(cls, name: str, port: int, *, device: str, token: str = TOKEN, answer_pings: bool = True,
                      echo_close: bool = True, rcvbuf: int | None = None) -> "Raw":
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if rcvbuf:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)  # before connect: sets the window
        sock.setblocking(False)
        loop = asyncio.get_running_loop()
        await asyncio.wait_for(loop.sock_connect(sock, ("127.0.0.1", port)), 10)
        reader, writer = await asyncio.open_connection(sock=sock)
        key = base64.b64encode(os.urandom(16)).decode()
        lines = [
            "GET /echobridge/ws HTTP/1.1",
            f"Host: 127.0.0.1:{port}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}",
            "Sec-WebSocket-Version: 13",
            f"Authorization: Bearer {token}",
            f"X-Device-Id: {device}",
        ]
        writer.write(("\r\n".join(lines) + "\r\n\r\n").encode())
        await writer.drain()
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 15)
        status = int(head.split(b" ", 2)[1])
        return cls(name, reader, writer, status, head, time.monotonic(), answer_pings, echo_close)

    async def _read_frame(self) -> tuple[int, bytes] | None:
        try:
            head = await self.reader.readexactly(2)
            n = head[1] & 0x7F
            if n == 126:
                n = int.from_bytes(await self.reader.readexactly(2), "big")
            elif n == 127:
                n = int.from_bytes(await self.reader.readexactly(8), "big")
            mask = await self.reader.readexactly(4) if head[1] & 0x80 else b""
            data = await self.reader.readexactly(n) if n else b""
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            return None
        if mask:
            data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        return head[0] & 0x0F, data

    async def _loop(self) -> None:
        try:
            while True:
                f = await self._read_frame()
                now = time.monotonic()
                if f is None:
                    self.eof_t = now
                    break
                op, data = f
                self.frames.append({"t": now, "op": op, "data": data})
                if op == 0x9 and self.answer_pings:
                    await self.send_frame(0xA, data)
                elif op == 0x8 and self.echo_close and not self.close_sent:
                    self.close_sent = True
                    await self.send_frame(0x8, data[:2])
                self._changed.set()
        except asyncio.CancelledError:
            raise
        except Exception as e:  # a send to a peer that already closed TCP
            self.err = repr(e)
            self.eof_t = self.eof_t or time.monotonic()
        finally:
            self._changed.set()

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
        self.last_sent_t = time.monotonic()

    async def send_json(self, event: dict[str, Any]) -> float:
        await self.send_frame(0x1, json.dumps(event, ensure_ascii=False).encode())
        assert self.last_sent_t is not None
        return self.last_sent_t

    async def wait(self, pred: Callable[[dict[str, Any]], bool], timeout: float, start: int = 0) -> dict | None:
        deadline = time.monotonic() + timeout
        while True:
            for f in self.frames[start:]:
                if pred(f):
                    return f
            if self.eof_t is not None:
                return None
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            self._changed.clear()
            try:
                await asyncio.wait_for(self._changed.wait(), left)
            except asyncio.TimeoutError:
                pass

    async def wait_eof(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while self.eof_t is None and time.monotonic() < deadline:
            self._changed.clear()
            try:
                await asyncio.wait_for(self._changed.wait(), max(0.01, deadline - time.monotonic()))
            except asyncio.TimeoutError:
                pass
        return self.eof_t is not None

    async def ping_rtt_ms(self, payload: bytes = b"tc-live", timeout: float = 5.0) -> float | None:
        """A client ping: the server answers it inside ws.read(), so a pong proves its reader is alive."""
        k = len(self.frames)
        t = time.monotonic()
        await self.send_frame(0x9, payload)
        f = await self.wait(lambda f: f["op"] == 0xA and f["data"] == payload, timeout, k)
        return None if f is None else (f["t"] - t) * 1000.0

    def pause(self) -> None:
        self.answer_pings = False
        self.echo_close = False
        self.writer.transport.pause_reading()
        self.paused_t = time.monotonic()

    def resume(self) -> None:
        self.writer.transport.resume_reading()

    def pings(self) -> list[float]:
        return [round(f["t"] - self.t_open, 2) for f in self.frames if f["op"] == 0x9]

    def close(self) -> None:
        try:
            self.writer.close()
        except Exception:
            pass
        if self._task:
            self._task.cancel()


def is_event(f: dict[str, Any], type_: str) -> bool:
    if f["op"] != 0x1:
        return False
    try:
        return json.loads(f["data"]).get("type") == type_
    except ValueError:
        return False


def text_events(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for f in frames:
        if f["op"] == 0x1:
            try:
                out.append(json.loads(f["data"]))
            except ValueError:
                out.append({"type": "__non_json__"})
    return out


def event_summary(frames: list[dict[str, Any]]) -> list[str]:
    """Text event types (session.closed with its reason) and control frames; runs of one kind become 'kind xN'."""
    names: list[str] = []
    for f in frames:
        if f["op"] == 0x1:
            try:
                e = json.loads(f["data"])
            except ValueError:
                names.append("non-json")
                continue
            t = str(e.get("type", ""))
            if t == "session.closed":
                t += "{" + str(e.get("reason")) + "}"
            names.append(t)
        elif f["op"] == 0x8:
            c = close_of(f)
            names.append(f"CLOSE {c[0]} {c[1]!r}")
        elif f["op"] == 0x9:
            names.append("PING")
        elif f["op"] == 0xA:
            names.append("PONG")
    out: list[str] = []
    run = 0
    for i, n in enumerate(names):
        run += 1
        if i + 1 == len(names) or names[i + 1] != n:
            out.append(n if run == 1 else f"{n} x{run}")
            run = 0
    return out


def close_of(f: dict[str, Any] | None) -> tuple[int | None, str]:
    if f is None:
        return None, ""
    d = f["data"]
    return (int.from_bytes(d[:2], "big") if len(d) >= 2 else None), d[2:].decode("utf-8", "replace")


def create_event() -> dict[str, Any]:
    return {"type": "session.create", "event_id": "tc_create", "session": default_session(),
            "extension": default_extension()}


async def raw_create(c: Raw) -> dict[str, Any]:
    k = len(c.frames)
    await c.send_json(create_event())
    f = await c.wait(lambda f: is_event(f, "session.created"), 15, k)
    if f is None:
        raise RuntimeError(f"{c.name}: no session.created; saw {event_summary(c.frames)}")
    await c.wait(lambda f: is_event(f, "session.updated"), 1.0, k)
    return json.loads(f["data"])


async def raw_session_close(c: Raw) -> dict[str, Any]:
    k = len(c.frames)
    await c.send_json({"type": "session.close", "event_id": "tc_close"})
    cf = await c.wait(lambda f: f["op"] == 0x8, 6, k)
    await c.wait_eof(7)
    code, reason = close_of(cf)
    return {"events": event_summary(c.frames[k:]), "close_code": code, "close_reason": reason,
            "eof": c.eof_t is not None}


async def raw_greeting(c: Raw, text: str, n_deltas: int = 5) -> None:
    k = len(c.frames)
    await c.send_json({"type": "speech_text_buffer.commit", "event_id": "tc_greet", "text": text})
    ok = await c.wait(lambda f: is_event(f, AUDIO_STARTED), 45, k)
    if ok is None:
        raise RuntimeError(f"{c.name}: greeting audio never started; saw {event_summary(c.frames[k:])}")
    deadline = time.monotonic() + 20
    while sum(1 for f in c.frames[k:] if is_event(f, AUDIO_DELTA)) < n_deltas:
        if time.monotonic() > deadline:
            raise RuntimeError(f"{c.name}: fewer than {n_deltas} audio deltas")
        await asyncio.sleep(0.01)


# ---------------------------------------------------------------------------------------------------------
# HTTP and the gateway log
# ---------------------------------------------------------------------------------------------------------

async def healthz(port: int) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=3) as cl:
        r = await cl.get(f"http://127.0.0.1:{port}/healthz")
        return r.json()


async def readyz(port: int) -> tuple[int, dict[str, Any]]:
    async with httpx.AsyncClient(timeout=3) as cl:
        r = await cl.get(f"http://127.0.0.1:{port}/readyz")
        return r.status_code, r.json()


async def active(port: int) -> Any:
    try:
        return (await healthz(port)).get("active")
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


async def wait_released(port: int, sid: str, timeout: float, step: float = 0.2) -> float | None:
    """Monotonic time at which /healthz.active stopped naming ``sid`` (null or another session)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        a = await active(port)
        if a is None or (isinstance(a, dict) and "session_id" in a and a["session_id"] != sid):
            return time.monotonic()
        await asyncio.sleep(step)
    return None


LOG_RE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}) +(\w+) +([\w.-]+): (.*)$")


def log_lines(path: Path) -> list[tuple[float, str]]:
    out = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        m = LOG_RE.match(line)
        if m:
            t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f").timestamp()
            out.append((t, f"{m.group(2)} {m.group(3)}: {m.group(4)}"))
    return out


def log_find(path: Path, pattern: str, since: float | None = None) -> tuple[float, re.Match] | None:
    rx = re.compile(pattern)
    for t, line in log_lines(path):
        if since is not None and t < since - 0.0015:
            continue
        m = rx.search(line)
        if m:
            return t, m
    return None


async def wait_log(path: Path, pattern: str, timeout: float, since: float | None = None):
    deadline = time.monotonic() + timeout
    while True:
        hit = log_find(path, pattern, since)
        if hit or time.monotonic() > deadline:
            return hit
        await asyncio.sleep(0.1)


def secret_counts(path: Path, env_file: Path) -> tuple[int, int]:
    """Lines of the log holding the deployment token / LLM key; the values are never printed."""
    env = read_env_file(env_file)
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    tok = env.get("ECHOBRIDGE_TOKEN", "")
    key = env.get("ECHOBRIDGE_LLM_API_KEY", "")
    return (sum(1 for ln in text.splitlines() if tok and tok in ln),
            sum(1 for ln in text.splitlines() if key and key in ln))


# ---------------------------------------------------------------------------------------------------------
# Server control
# ---------------------------------------------------------------------------------------------------------

def become_subreaper() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_CHILD_SUBREAPER)")


def ppid_of(pid: int) -> int | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("PPid:"):
                return int(line.split()[1])
    except OSError:
        return None
    return None


class Server:
    """A server started by ``phase9_gateway.sh start`` (``start()``) or by this process (``spawn()``); its exit
    code is collected with waitpid() in both cases."""

    def __init__(self, args: argparse.Namespace, llm: FakeLLM):
        self.args = args
        self.llm = llm
        self.port = args.port
        self.run = Path(args.run_dir)
        self.pid: int | None = None
        self.log: Path | None = None
        self.exit: tuple[int, float] | None = None  # (exit code, wall time of the exit)
        self.ready_ms: float | None = None
        self.start_out = ""
        self.stop_out = ""
        self._done = threading.Event()
        self._proc: subprocess.Popen | None = None
        self.n_starts = 0

    def overrides(self) -> dict[str, str]:
        return {
            "ECHOBRIDGE_DEV": "0",
            "ECHOBRIDGE_TOKEN": TOKEN,
            "ECHOBRIDGE_LLM_BACKEND": "deepseek",
            "ECHOBRIDGE_LLM_URL": self.llm.chat_url,
            "ECHOBRIDGE_LLM_API_KEY": "bb-llm-key",
            "ECHOBRIDGE_LLM_MODEL": self.llm.model,
            "ECHOBRIDGE_ENABLE_PROBE": "0",
            "ECHOBRIDGE_LOG_LEVEL": "INFO",
        }

    def _script_env(self) -> dict[str, str]:
        e = dict(os.environ)
        e.update({"PORT": str(self.port), "RUN": str(self.run), "LOCK": self.args.inner_lock})
        return e

    def _reap(self) -> None:
        assert self.pid is not None
        _, status = os.waitpid(self.pid, 0)
        self.exit = (os.waitstatus_to_exitcode(status), time.time())
        self._done.set()

    def start(self) -> None:
        """phase9_gateway.sh start KEY=VALUE...: blocks until /readyz is 200."""
        self.exit = None
        self._done.clear()
        cmd = ["bash", str(GW_SH), "start"] + [f"{k}={v}" for k, v in self.overrides().items()]
        p = subprocess.run(cmd, cwd=ROOT, env=self._script_env(), pass_fds=self.args.pass_fds,
                           capture_output=True, text=True, timeout=700)
        self.start_out = (p.stdout + p.stderr).strip()
        log(f"start: {self.start_out}")
        if p.returncode != 0:
            raise RuntimeError(f"phase9_gateway.sh start failed (rc {p.returncode})")
        self.pid = int((self.run / "server.pid").read_text().strip())
        self.log = Path((self.run / "server.log_path").read_text().strip())
        if ppid_of(self.pid) != os.getpid():
            raise RuntimeError(f"server {self.pid} not adopted (PPid {ppid_of(self.pid)}); cannot get its exit code")
        m = re.search(r"ready after (\d+) ms", self.start_out)
        self.ready_ms = float(m.group(1)) if m else None
        self.n_starts += 1
        threading.Thread(target=self._reap, daemon=True).start()

    async def stop(self) -> float:
        """phase9_gateway.sh stop (SIGINT, SIGKILL after 25 s); returns the wall time it was invoked."""
        t = time.time()
        p = await asyncio.to_thread(subprocess.run, ["bash", str(GW_SH), "stop"], cwd=ROOT,
                                    env=self._script_env(), capture_output=True, text=True, timeout=90)
        self.stop_out = (p.stdout + p.stderr).strip()
        log(f"stop: {self.stop_out}")
        await asyncio.to_thread(self._done.wait, 30)
        return t

    def spawn(self, log_path: Path) -> None:
        """Start the server as this process's child, with the env phase9_gateway.sh start would give it."""
        self.exit = None
        self._done.clear()
        env = dict(os.environ)
        env.update(read_env_file(self.args.env_file))
        env.update({"ECHOBRIDGE_PORT": str(self.port), "ECHOBRIDGE_BIND": "127.0.0.1",
                    "LD_LIBRARY_PATH": os.path.expanduser("~/build/fork-snap/bin")})
        env.update(self.overrides())
        self.log = log_path
        logf = open(log_path, "wb")
        self._proc = subprocess.Popen([self.args.srv], cwd=ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, start_new_session=True,
                                      pass_fds=self.args.pass_fds)
        logf.close()
        self.pid = self._proc.pid
        self.n_starts += 1
        threading.Thread(target=self._reap, daemon=True).start()

    def running(self) -> bool:
        return self.pid is not None and self.exit is None


# ---------------------------------------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------------------------------------

class Checks:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def add(self, name: str, ok: bool, detail: Any = "") -> None:
        self.items.append({"check": name, "ok": bool(ok), "detail": detail})
        log(f"  {'PASS' if ok else 'FAIL'} {name}: {detail}")

    @property
    def ok(self) -> bool:
        return all(i["ok"] for i in self.items)


async def case_d(S: Server) -> dict[str, Any]:
    C = Checks()
    res: dict[str, Any] = {}
    h = await Raw.connect("d-holder", S.port, device="tc-d-holder")
    sid = (await raw_create(h))["session"]["id"]
    for tag, echo in (("d1", True), ("d2", False)):
        b = await Raw.connect(f"{tag}-busy", S.port, device="tc-d-other", echo_close=echo)
        cf = await b.wait(lambda f: f["op"] == 0x8, 10)
        await b.wait_eof(12)
        code, reason = close_of(cf)
        res[tag] = {"echo_close": echo, "http_status": b.status, "close_code": code, "close_reason": reason,
                    "close_ms": r1((cf["t"] - b.t_open) * 1000) if cf else None,
                    "tcp_eof_ms": r1((b.eof_t - b.t_open) * 1000) if b.eof_t else None,
                    "frames": event_summary(b.frames)}
        log(f"{tag}: {res[tag]}")
        C.add(f"{tag} 101 then close 1013 'busy'", b.status == 101 and code == 1013 and reason == "busy",
              f"status {b.status} close {code} {reason!r}")
        C.add(f"{tag} no events before the close", not text_events(b.frames), event_summary(b.frames))
        b.close()
    a = await active(S.port)
    rtt = await h.ping_rtt_ms()
    res["holder_after"] = {"active": a, "ping_rtt_ms": r1(rtt)}
    C.add("holder still active and open", isinstance(a, dict) and a.get("session_id") == sid and not a.get("closed")
          and rtt is not None, res["holder_after"])
    res["holder_close"] = await raw_session_close(h)
    C.add("holder session.close -> session.closed{client}, close 1000",
          res["holder_close"]["events"][:1] == ["session.closed{client}"] and res["holder_close"]["close_code"] == 1000,
          res["holder_close"])
    h.close()
    res["released"] = await wait_released(S.port, sid, 10) is not None
    return {"result": res, "checks": C.items, "ok": C.ok}


async def case_e(S: Server, stalled: bool) -> dict[str, Any]:
    """Supersede of a same-device client that has stopped reading."""
    C = Checks()
    tag = "e2" if stalled else "e1"
    dev = f"tc-{tag}"
    assert S.log is not None
    o = await Raw.connect(f"{tag}-old", S.port, device=dev, rcvbuf=SMALL_RCVBUF if stalled else None)
    sid_old = (await raw_create(o))["session"]["id"]
    if stalled:
        await raw_greeting(o, LONG_GREETING)
        o.pause()
        t_last_client = o.last_sent_t
        await asyncio.sleep(2.0)  # the server's writes to it block meanwhile
    else:
        await asyncio.sleep(1.5)
        o.pause()
        # an ignored event: the server's 20 s read window restarts here, so the old reader's exit is due 20 s
        # after this frame (the case's worst case is a supersede right after the last frame)
        t_last_client = await o.send_json({"type": "tc.noop", "event_id": "tc_noop"})
        await asyncio.sleep(0.3)
    t_conn = time.monotonic()
    n = await Raw.connect(f"{tag}-new", S.port, device=dev)
    t_101 = time.monotonic()
    created = await raw_create(n)
    t_created = next(f["t"] for f in n.frames if is_event(f, "session.created"))
    sid_new = created["session"]["id"]
    ended = await wait_log(S.log, rf"session ended id={sid_old}\b", 45)
    sup = log_find(S.log, rf"superseding old session {sid_old}\b")
    took = log_find(S.log, rf"supersede close of {sid_old} took ([\d.]+) ms")
    send_failed = log_find(S.log, rf"send failed session={sid_old}\b")
    closed_line = log_find(S.log, rf"session closed id={sid_old} reason=superseded code=(\d+) close_ms=([\d.]+)")
    o.resume()
    await o.wait_eof(5)
    after_pause = [f for f in o.frames if o.paused_t is not None and f["t"] >= o.paused_t]
    res = {
        "old": sid_old, "new": sid_new,
        "new_101_ms": r1((t_101 - t_conn) * 1000),
        "new_created_after_connect_ms": r1((t_created - t_conn) * 1000),
        "supersede_close_ms": float(took[1].group(1)) if took else None,
        "old_close_line": closed_line[1].group(0) if closed_line else None,
        "old_send_failed_after_pause_s": r3(send_failed[0] - wall(o.paused_t)) if send_failed and o.paused_t else None,
        "old_handler_exit_after_supersede_s": r3(ended[0] - sup[0]) if ended and sup else None,
        "old_handler_exit_after_last_client_frame_s": r3(ended[0] - wall(t_last_client)) if ended else None,
        "old_end_line": ended[1].group(0) if ended else None,
        "old_frames_after_pause": event_summary(after_pause),
        "old_tcp_eof": o.eof_t is not None,
    }
    log(f"{tag}: {res}")
    C.add("new session created", bool(sid_new) and sid_new != sid_old, res["new_created_after_connect_ms"])
    if stalled:
        C.add("new session created within one blocked write (≤ 5.5 s)", res["new_created_after_connect_ms"] <= 5500,
              res["new_created_after_connect_ms"])
    else:
        C.add("new session created at once (< 1 s)", res["new_created_after_connect_ms"] < 1000,
              res["new_created_after_connect_ms"])
    ex = res["old_handler_exit_after_supersede_s"]
    C.add("old handler exits within kReadTimeoutS + 0.1 s of the supersede", ex is not None and ex <= 20.1, ex)
    if not stalled:
        oc = res["old_frames_after_pause"]
        C.add("old client got session.closed{superseded} then close 1000",
              "session.closed{superseded}" in oc and any(s.startswith("CLOSE 1000") for s in oc), oc)
    res["new_close"] = await raw_session_close(n)
    C.add("new session closes normally", res["new_close"]["close_code"] == 1000, res["new_close"])
    o.close()
    n.close()
    await wait_released(S.port, sid_new, 10)
    return {"result": res, "checks": C.items, "ok": C.ok}


async def case_b(S: Server, mode: str) -> dict[str, Any]:
    """b1 'noping': reads, never answers pings; b2 'silent': stops reading after created; b3 'stall': stops
    reading mid-greeting with a small receive window."""
    C = Checks()
    tag = {"noping": "b1", "silent": "b2", "stall": "b3"}[mode]
    assert S.log is not None
    c = await Raw.connect(f"{tag}-{mode}", S.port, device=f"tc-{tag}", answer_pings=False, echo_close=False,
                          rcvbuf=SMALL_RCVBUF if mode == "stall" else None)
    sid = (await raw_create(c))["session"]["id"]
    if mode == "silent":
        c.pause()
    elif mode == "stall":
        await raw_greeting(c, LONG_GREETING)
        c.pause()
    t_rel = await wait_released(S.port, sid, 100)
    ended = await wait_log(S.log, rf"session ended id={sid}\b", 10)
    loop_end = log_find(S.log, rf"session {sid} receive loop ended \(peer close (-?\d+)\)")
    send_failed = log_find(S.log, rf"send failed session={sid}\b")
    if mode != "noping":
        c.resume()
    await c.wait_eof(8)
    cf = next((f for f in c.frames if f["op"] == 0x8), None)
    code, reason = close_of(cf)
    res = {
        "session": sid,
        "pings_s": c.pings(),
        "close_frame_s": r3(cf["t"] - c.t_open) if cf and mode == "noping" else None,
        "close_code": code, "close_reason": reason,
        "tcp_eof_s": r3(c.eof_t - c.t_open) if c.eof_t and mode == "noping" else None,
        "slot_released_s": r3(t_rel - c.t_open) if t_rel else None,
        "slot_released_after_pause_s": r3(t_rel - c.paused_t) if t_rel and c.paused_t else None,
        "handler_end_s": r3(ended[0] - wall(c.t_open)) if ended else None,
        "send_failed_after_pause_s": r3(send_failed[0] - wall(c.paused_t)) if send_failed and c.paused_t else None,
        "receive_loop_line": loop_end[1].group(0) if loop_end else None,
        "frames_after_created": event_summary([f for f in c.frames if f["op"] != 0x1 or not (
            is_event(f, "session.created") or is_event(f, "session.updated"))])[-8:],
    }
    log(f"{tag}: {res}")
    rel = res["slot_released_s"]
    if mode == "noping":
        C.add("first ping at ~20 s", bool(res["pings_s"]) and 19.0 <= res["pings_s"][0] <= 21.5, res["pings_s"])
    elif mode == "silent":
        # a paused client sees the frames only when it reads again: only their order is observable
        ops = [f["op"] for f in c.frames if f["op"] in (0x8, 0x9)]
        C.add("a ping came before the close (read after the release)", 0x9 in ops and 0x8 in ops
              and ops.index(0x9) < ops.index(0x8), res["frames_after_created"])
    if mode in ("noping", "silent"):
        C.add("slot released at 40-45 s", rel is not None and 39.5 <= rel <= 45.5, rel)
        C.add("close 1001 'pong timeout' sent", code == 1001 and reason == "pong timeout", (code, reason))
    else:
        C.add("slot released within 45 s of the stall", res["slot_released_after_pause_s"] is not None
              and res["slot_released_after_pause_s"] <= 45.5, res["slot_released_after_pause_s"])
    C.add("handler ended (gateway log)", ended is not None, res["handler_end_s"])
    c.close()
    return {"result": res, "checks": C.items, "ok": C.ok}


VERY_LONG_GREETING = LONG_GREETING * 5  # ≈ 1 min of audio: more than a loopback send buffer takes


def send_q(port: int, cport: int) -> int | None:
    """Send-Q of the server's socket to client port ``cport`` (ss, no root needed)."""
    out = subprocess.run(["ss", "-Htn", "state", "established", f"( sport = :{port} and dport = :{cport} )"],
                         capture_output=True, text=True).stdout.split()
    return int(out[1]) if len(out) >= 2 else None


async def wait_send_blocked(port: int, cport: int, timeout: float, steady_s: float = 1.0,
                            min_q: int = 65536) -> tuple[float | None, list[tuple[float, int | None]]]:
    """Monotonic time from which the server's send queue to the client stopped growing (its writes block)."""
    deadline = time.monotonic() + timeout
    hist: list[tuple[float, int | None]] = []
    last: int | None = None
    steady_from: float | None = None
    while time.monotonic() < deadline:
        q = await asyncio.to_thread(send_q, port, cport)
        now = time.monotonic()
        hist.append((now, q))
        if q is None:
            return None, hist
        if q != last:
            steady_from = now
            last = q
        elif q >= min_q and steady_from is not None and now - steady_from >= steady_s:
            return steady_from, hist
        await asyncio.sleep(0.1)
    return None, hist


async def case_stall(S: Server, supersede: bool) -> dict[str, Any]:
    """The client stops reading mid-greeting until the server's writes to it block (Send-Q full, R12).
    e3: then the same device reconnects (supersede during a blocked write, §2.4 worst case).
    b4: nothing else happens; when is the slot released?"""
    C = Checks()
    tag = "e3" if supersede else "b4"
    dev = f"tc-{tag}"
    assert S.log is not None
    o = await Raw.connect(f"{tag}-old", S.port, device=dev, rcvbuf=SMALL_RCVBUF)
    sid_old = (await raw_create(o))["session"]["id"]
    await raw_greeting(o, VERY_LONG_GREETING)
    cport = o.writer.get_extra_info("sockname")[1]
    o.pause()
    blocked, hist = await wait_send_blocked(S.port, cport, 90)
    res: dict[str, Any] = {
        "old": sid_old,
        "send_q_bytes_at_block": hist[-1][1] if hist else None,
        "writes_blocked_after_pause_s": r3(blocked - o.paused_t) if blocked and o.paused_t else None,
    }
    C.add("server writes to the stalled client block (Send-Q steady ≥ 64 KiB)", blocked is not None,
          (res["send_q_bytes_at_block"], res["writes_blocked_after_pause_s"]))
    if supersede:
        await asyncio.sleep(0.5)
        t_conn = time.monotonic()
        n = await Raw.connect(f"{tag}-new", S.port, device=dev)
        created = await raw_create(n)
        t_created = next(f["t"] for f in n.frames if is_event(f, "session.created"))
        res["new"] = created["session"]["id"]
        res["new_created_after_connect_ms"] = r1((t_created - t_conn) * 1000)
        res["new_created_after_block_s"] = r3(t_created - blocked) if blocked else None
    else:
        t_rel = await wait_released(S.port, sid_old, 120)
        res["slot_released_after_pause_s"] = r3(t_rel - o.paused_t) if t_rel and o.paused_t else None
        res["slot_released_after_open_s"] = r3(t_rel - o.t_open) if t_rel else None
    ended = await wait_log(S.log, rf"session ended id={sid_old}\b", 60)
    sup = log_find(S.log, rf"superseding old session {sid_old}\b")
    took = log_find(S.log, rf"supersede close of {sid_old} took ([\d.]+) ms")
    failed = log_find(S.log, rf"send failed session={sid_old}\b")
    closed_line = log_find(S.log, rf"session closed id={sid_old} reason=\w+ code=\d+ close_ms=[\d.]+")
    res.update({
        "supersede_close_ms": float(took[1].group(1)) if took else None,
        "send_failed_after_pause_s": r3(failed[0] - wall(o.paused_t)) if failed and o.paused_t else None,
        "send_failed_after_block_s": r3(failed[0] - wall(blocked)) if failed and blocked else None,
        "old_close_line": closed_line[1].group(0) if closed_line else None,
        "old_handler_exit_after_pause_s": r3(ended[0] - wall(o.paused_t)) if ended and o.paused_t else None,
        "old_handler_exit_after_supersede_s": r3(ended[0] - sup[0]) if ended and sup else None,
        "old_handler_exit_after_send_failed_s": r3(ended[0] - failed[0]) if ended and failed else None,
        "old_end_line": ended[1].group(0) if ended else None,
        "pings_before_pause_s": o.pings(),
    })
    o.resume()
    await o.wait_eof(10)
    res["old_frames_tail"] = event_summary(o.frames)[-5:]
    log(f"{tag}: {res}")
    if supersede:
        C.add("new session created within the blocked write's timeout (≤ 5.5 s)",
              res["new_created_after_connect_ms"] <= 5500, res["new_created_after_connect_ms"])
        # The supersede's close() waits for the blocked write to fail; that failure marks the socket closed
        # (httplib send_frame), and the reader leaves at its next read timeout: ≤ kReadTimeoutS after the failed
        # write, ≤ write timeout (5 s) + kReadTimeoutS after the supersede.
        C.add("old handler exits within kReadTimeoutS + 0.1 s of the failed write",
              res["old_handler_exit_after_send_failed_s"] is not None and res["old_handler_exit_after_send_failed_s"] <= 20.1,
              res["old_handler_exit_after_send_failed_s"])
        C.add("old handler exits within write timeout + kReadTimeoutS + 0.1 s of the supersede",
              res["old_handler_exit_after_supersede_s"] is not None and res["old_handler_exit_after_supersede_s"] <= 25.1,
              res["old_handler_exit_after_supersede_s"])
        res["new_close"] = await raw_session_close(n)
        C.add("new session closes normally", res["new_close"]["close_code"] == 1000, res["new_close"])
        n.close()
        await wait_released(S.port, res["new"], 10)
    else:
        rel = res["slot_released_after_pause_s"]
        C.add("slot released within 45 s of the stall (Py: ping 20 s + pong timeout 20 s)",
              rel is not None and rel <= 45.5, rel)
    C.add("handler ended (gateway log)", ended is not None, res["old_end_line"])
    o.close()
    return {"result": res, "checks": C.items, "ok": C.ok}


async def case_a(S: Server, idle_s: float) -> tuple[dict[str, Any], Raw]:
    C = Checks()
    c = await Raw.connect("a-idle", S.port, device="tc-a")
    sid = (await raw_create(c))["session"]["id"]
    k = len(c.frames)
    t0 = time.monotonic()
    checks_h: list[Any] = []
    while time.monotonic() - t0 < idle_s:
        if c.eof_t is not None or any(f["op"] == 0x8 for f in c.frames[k:]):
            break
        await asyncio.sleep(min(30.0, idle_s - (time.monotonic() - t0)))
        a = await active(S.port)
        checks_h.append((round(time.monotonic() - t0), isinstance(a, dict) and a.get("session_id") == sid
                         and not a.get("closed")))
        log(f"a: {round(time.monotonic() - t0)} s idle, pings {len(c.pings())}, active ok {checks_h[-1][1]}")
    idle = time.monotonic() - t0
    other = event_summary([f for f in c.frames[k:] if f["op"] != 0x9])
    rtt = await c.ping_rtt_ms()
    pings = c.pings()
    gaps = [round(b - a, 2) for a, b in zip(pings, pings[1:])]
    res = {"session": sid, "idle_s": r1(idle), "n_pings": len(pings), "first_ping_s": pings[0] if pings else None,
           "ping_gap_min_s": min(gaps) if gaps else None, "ping_gap_max_s": max(gaps) if gaps else None,
           "client_ping_rtt_ms_at_end": r1(rtt), "frames_other_than_pings": other,
           "healthz_samples_ok": sum(1 for _, ok in checks_h if ok), "healthz_samples": len(checks_h)}
    log(f"a: {res}")
    C.add(f"connected after {idle_s:.0f} s idle (past the 300 s backstop)", idle >= idle_s - 0.5 and c.eof_t is None, r1(idle))
    C.add("reader alive at the end (client ping answered)", rtt is not None, r1(rtt))
    C.add("no event or close during the idle period", not other, other)
    C.add("server kept pinging every ~20 s", len(pings) >= int(idle_s // 20) - 1 and (not gaps or max(gaps) < 21.5),
          (len(pings), res["ping_gap_max_s"]))
    C.add("/healthz names the session throughout", all(ok for _, ok in checks_h), checks_h)
    return {"result": res, "checks": C.items, "ok": C.ok}, c


def stop_log_breakdown(path: Path, sid: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    sig = log_find(path, r"signal (\d+): shutting down")
    out["t_signal"] = sig[0] if sig else None
    m = log_find(path, r"shutdown: active session closed in ([\d.]+) ms")
    out["active_session_close_ms"] = float(m[1].group(1)) if m else None
    if sid:
        m = log_find(path, rf"session closed id={sid} reason=(\w+) code=(\d+) close_ms=([\d.]+)")
        out["session_closed_line"] = m[1].group(0) if m else None
        m = log_find(path, rf"session ended id={sid} turn_join_ms=([\d.]+) total_ms=([\d.]+)")
        if m:
            out["session_turn_join_ms"] = float(m[1].group(1))
            out["session_shutdown_total_ms"] = float(m[1].group(2))
            out["session_ended_after_signal_ms"] = r1((m[0] - sig[0]) * 1000) if sig else None
    m = log_find(path, r"stopped: signal -> handlers done (\d+) ms, loader join (\d+) ms, engine teardown (\d+) ms")
    if m:
        out["handlers_done_ms"] = int(m[1].group(1))
        out["loader_join_ms"] = int(m[1].group(2))
        out["engine_teardown_ms"] = int(m[1].group(3))
        out["stopped_line_after_signal_ms"] = r1((m[0] - sig[0]) * 1000) if sig else None
    return out


async def case_c(S: Server, c: Raw, sid: str) -> dict[str, Any]:
    C = Checks()
    assert S.log is not None
    k = len(c.frames)
    stop = asyncio.create_task(S.stop())
    cf = await c.wait(lambda f: f["op"] == 0x8, 30, k)
    await c.wait_eof(10)
    t_inv = await stop
    br = stop_log_breakdown(S.log, sid)
    ts = br.get("t_signal")
    closed_f = next((f for f in c.frames[k:] if is_event(f, "session.closed")), None)
    code, reason = close_of(cf)
    res = {
        "frames_after_sigint": event_summary(c.frames[k:]),
        "close_code": code, "close_reason": reason,
        "signal_after_stop_invoked_ms": r1((ts - t_inv) * 1000) if ts else None,
        "session_closed_after_signal_ms": r1((wall(closed_f["t"]) - ts) * 1000) if closed_f and ts else None,
        "close_frame_after_signal_ms": r1((wall(cf["t"]) - ts) * 1000) if cf and ts else None,
        "tcp_eof_after_signal_ms": r1((wall(c.eof_t) - ts) * 1000) if c.eof_t and ts else None,
        "exit_code": S.exit[0] if S.exit else None,
        "exit_after_signal_ms": r1((S.exit[1] - ts) * 1000) if S.exit and ts else None,
        "log": br, "stop_out": S.stop_out,
    }
    log(f"c: {res}")
    texts = [e for e in text_events(c.frames[k:])]
    C.add("only session.closed{shutdown} before the close",
          [(e.get("type"), e.get("reason")) for e in texts] == [("session.closed", "shutdown")], res["frames_after_sigint"])
    C.add("close 1012", code == 1012, (code, reason))
    C.add("exit code 0", res["exit_code"] == 0, res["exit_code"])
    C.add("exit well under 25 s (< 10 s)", res["exit_after_signal_ms"] is not None and res["exit_after_signal_ms"] < 10000,
          res["exit_after_signal_ms"])
    c.close()
    return {"result": res, "checks": C.items, "ok": C.ok}


class GwShim:
    """What harness.Ws.connect needs from a Gateway."""

    def __init__(self, port: int, token: str):
        self.port = port
        self.token = token

    def ws_url_for(self, path: str = "/echobridge/ws", query: str = "") -> str:
        return f"ws://127.0.0.1:{self.port}{path}" + (f"?{query}" if query else "")


async def case_f(S: Server, llm: FakeLLM, rep: int) -> dict[str, Any]:
    C = Checks()
    S.start()
    assert S.log is not None
    llm.reset(Reply(text=LONG_ANSWER, chunk_delay_s=0.15))
    ws = await Ws.connect(GwShim(S.port, TOKEN), headers={"X-Device-Id": f"tc-f{rep}"})
    created = await ws.session_create()
    sid = created["session"]["id"]
    n = ws.index()
    n_chat0 = len(llm.chat_requests())
    await ws.say(load_pcm16k("blackbox-audio/thanks.wav"))
    comp = await ws.wait_for(COMPLETED, after=n, timeout=30)
    st = await ws.wait_for(AUDIO_STARTED, after=n, timeout=30)
    rid = st.data["response_id"]
    deadline = time.monotonic() + 20
    while sum(1 for e in ws.events[n:] if e.type == AUDIO_DELTA and e.data.get("response_id") == rid) < 10:
        if time.monotonic() > deadline:
            raise RuntimeError("f: fewer than 10 audio deltas")
        await asyncio.sleep(0.01)
    chats = llm.chat_requests()[n_chat0:]
    req = chats[-1] if chats else None
    pre = {"transcript": comp.data.get("transcript"), "chat_requests": len(chats),
           "llm_streaming": bool(req and req.ended_at is None),
           "text_deltas": sum(1 for e in ws.events[n:] if e.type == TEXT_DELTA),
           "audio_deltas": sum(1 for e in ws.events[n:] if e.type == AUDIO_DELTA)}
    k = ws.index()
    stop = asyncio.create_task(S.stop())
    try:
        await asyncio.wait_for(ws.closed.wait(), 30)
    except asyncio.TimeoutError:
        pass
    t_inv = await stop
    br = stop_log_breakdown(S.log, sid)
    ts = br.get("t_signal")
    after = ws.events[k:]
    closed_ev = next((e for e in after if e.type == "session.closed"), None)
    # received after the signal's log time: anything the server sent once it had the signal
    after_sig = [e for e in after if ts is not None and wall(e.t) is not None and wall(e.t) > ts]
    res = {
        "rep": rep, "ready_ms": S.ready_ms, "before_sigint": pre,
        "events_after_stop_invoked": event_summary([{"op": 1, "data": json.dumps(e.data), "t": e.t} for e in after]),
        "events_received_after_signal": event_summary([{"op": 1, "data": json.dumps(e.data), "t": e.t}
                                                       for e in after_sig]),
        "close_code": ws.close_code, "close_reason": ws.close_reason,
        "signal_after_stop_invoked_ms": r1((ts - t_inv) * 1000) if ts else None,
        "session_closed_after_signal_ms": r1((wall(closed_ev.t) - ts) * 1000) if closed_ev and ts else None,
        "llm_request_aborted": bool(req and req.aborted),
        "llm_request_end_after_signal_ms": r1((wall(req.ended_at) - ts) * 1000) if req and req.ended_at and ts else None,
        "exit_code": S.exit[0] if S.exit else None,
        "exit_after_signal_ms": r1((S.exit[1] - ts) * 1000) if S.exit and ts else None,
        "log": br, "stop_out": S.stop_out,
    }
    log(f"f{rep}: {res}")
    late = [e.type for e in after if e.type in ("response.canceled", "response.done")]
    C.add("turn running at SIGINT (LLM streaming, TTS audio flowing)",
          pre["llm_streaming"] and pre["audio_deltas"] >= 10, pre)
    C.add("session.closed{shutdown} last event, then close 1012",
          closed_ev is not None and closed_ev.data.get("reason") == "shutdown" and after[-1] is closed_ev
          and ws.close_code == 1012, (res["events_after_stop_invoked"][-3:], ws.close_code))
    # informational: a frame the pacer was sending when the signal came may still land after the log time
    log(f"  info: received after the signal's log time: {res['events_received_after_signal']}")
    C.add("no response.canceled / response.done after SIGINT", not late, late)
    C.add("LLM stream aborted", res["llm_request_aborted"], res["llm_request_end_after_signal_ms"])
    C.add("exit code 0", res["exit_code"] == 0, res["exit_code"])
    C.add("exit well under 25 s (< 10 s)", res["exit_after_signal_ms"] is not None and res["exit_after_signal_ms"] < 10000,
          res["exit_after_signal_ms"])
    try:
        await ws.close()
    except Exception:  # noqa: BLE001
        pass
    return {"result": res, "checks": C.items, "ok": C.ok}


# ---- g: page cache ------------------------------------------------------------------------------------

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]


def resident_fraction(path: str) -> float:
    size = os.path.getsize(path)
    if size == 0:
        return 1.0
    page = os.sysconf("SC_PAGE_SIZE")
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = _libc.mmap(None, size, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
        if addr in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), "mmap")
        pages = (size + page - 1) // page
        vec = (ctypes.c_ubyte * pages)()
        try:
            if _libc.mincore(addr, size, vec) != 0:
                raise OSError(ctypes.get_errno(), "mincore")
        finally:
            _libc.munmap(addr, size)
        return round(1.0 - bytes(vec).count(0) / pages, 4)
    finally:
        os.close(fd)


def evict(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def warm(path: str) -> float:
    t = time.monotonic()
    with open(path, "rb") as f:
        while f.read(8 << 20):
            pass
    return time.monotonic() - t


# The server's defaults (engine/src/config.h:249-253), used when the env file does not set the key
MODEL_DEFAULTS = {
    "ECHOBRIDGE_ASR_GGUF": "~/models/echobridge/qwen3asr-0.6b-text-q8_0.gguf",
    "ECHOBRIDGE_ASR_MMPROJ_GGUF": "~/models/echobridge/qwen3asr-0.6b-mmproj-q8_0.gguf",
    "ECHOBRIDGE_TTS_TALKER_GGUF": "~/models/echobridge/qwen3tts-0.6b-talker-q8_0.gguf",
    "ECHOBRIDGE_TTS_MMPROJ_GGUF": "~/models/echobridge/qwen3tts-0.6b-mmproj-q8_0.gguf",
    "ECHOBRIDGE_VAD_GGUF": "~/models/echobridge/silero-vad-6.2.3-f32.gguf",
}


def model_files(env_file: Path) -> list[str]:
    env = read_env_file(env_file)
    out = []
    for k, default in MODEL_DEFAULTS.items():
        p = os.path.expanduser(env.get(k, "").strip() or default)
        if os.path.isfile(p):
            out.append(os.path.realpath(p))
    return out


async def g_run(S: Server, args: argparse.Namespace, label: str, files: list[str], when: str | None,
                frac: float, cold: dict[str, float]) -> dict[str, Any]:
    """One cold start.  when=None: to ready, then SIGINT; 'asr' / 'tts': SIGINT that far into that load."""
    for p in files:
        evict(p)
    res_before = {os.path.basename(p): resident_fraction(p) for p in files}
    log(f"{label}: resident after eviction {res_before}")
    logp = Path(args.out) / f"server_{label}.log"
    t0 = time.monotonic()
    S.spawn(logp)
    states: list[tuple[float, dict[str, str]]] = []
    t_sig = None
    phase_t0 = None
    ready_t = None
    body: dict[str, Any] = {}
    while time.monotonic() - t0 < 600 and S.exit is None:
        try:
            code, body = await readyz(S.port)
            ws_ = {k: v.get("state") for k, v in body.get("workers", {}).items()}
        except Exception:  # noqa: BLE001
            code, ws_ = 0, {}
        now = time.monotonic()
        if not states or states[-1][1] != ws_:
            states.append((round(now - t0, 2), ws_))
        if code == 200:
            ready_t = now
            break
        if when == "asr" and ws_.get("vad") == "loaded" and ws_.get("asr") == "loading":
            phase_t0 = phase_t0 or now
            if now - phase_t0 >= frac * cold.get("asr", 4.0):
                break
        if when == "tts" and ws_.get("asr") == "loaded" and ws_.get("tts") == "loading":
            phase_t0 = phase_t0 or now
            if now - phase_t0 >= frac * cold.get("tts", 4.0):
                break
        await asyncio.sleep(0.05)
    t_sig = time.monotonic()
    os.kill(S.pid, signal.SIGINT)
    await asyncio.to_thread(S._done.wait, 120)
    if S.exit is None:
        log(f"{label}: no exit 120 s after SIGINT: SIGKILL")
        os.kill(S.pid, signal.SIGKILL)
        await asyncio.to_thread(S._done.wait, 10)
    br = stop_log_breakdown(logp, None)
    res = {
        "label": label, "sigint_when": when or "after ready", "resident_before": res_before,
        "states": states,
        "ready_s": r3(ready_t - t0) if ready_t else None,
        "workers_at_ready": {k: {"load_s": v.get("load_s"), "vram_mb": v.get("vram_mb")}
                             for k, v in body.get("workers", {}).items()} if ready_t else None,
        "models_served": sorted({os.path.realpath(v[f]) for v in body.get("workers", {}).values()
                                 for f in ("model", "mmproj") if v.get(f)}),
        "sigint_at_s": r3(t_sig - t0),
        "sigint_into_phase_s": r3(t_sig - phase_t0) if phase_t0 else None,
        "exit_code": S.exit[0] if S.exit else None,
        "exit_after_sigint_s": r3(S.exit[1] - wall(t_sig)) if S.exit else None,
        "log": br,
        "log_lines_tail": [ln for _, ln in log_lines(logp)][-6:],
    }
    tok, key = secret_counts(logp, Path(args.env_file))
    res["log_secret_lines"] = {"token": tok, "llm_key": key}
    if tok or key:
        logp.unlink()
        res["log_removed"] = True
    log(f"{label}: {res}")
    return res


async def case_g(S: Server, args: argparse.Namespace) -> dict[str, Any]:
    C = Checks()
    files = model_files(Path(args.env_file))
    out: dict[str, Any] = {"files": {os.path.basename(p): os.path.getsize(p) for p in files},
                           "resident_initial": {os.path.basename(p): resident_fraction(p) for p in files}}
    # eviction works without root?
    for p in files:
        evict(p)
    out["resident_after_first_eviction"] = {os.path.basename(p): resident_fraction(p) for p in files}
    cold_ok = len(files) == len(MODEL_DEFAULTS) and all(v < 0.05 for v in out["resident_after_first_eviction"].values())
    C.add("page cache of the model files dropped without root (posix_fadvise DONTNEED)", cold_ok,
          out["resident_after_first_eviction"])
    runs = []
    try:
        g0 = await g_run(S, args, "g0", files, None, 0.0, {})
        runs.append(g0)
        C.add("the evicted files are the ones the server loads (/readyz paths)",
              bool(g0["models_served"]) and set(g0["models_served"]) <= set(files), g0["models_served"])
        wk = g0.get("workers_at_ready") or {}
        cold = {"asr": float((wk.get("asr") or {}).get("load_s") or 4.0),
                "tts": float((wk.get("tts") or {}).get("load_s") or 4.0)}
        out["cold_load_s"] = cold
        runs.append(await g_run(S, args, "g1", files, "asr", args.g_frac, cold))
        runs.append(await g_run(S, args, "g2", files, "tts", args.g_frac, cold))
    finally:
        t = time.monotonic()
        for p in files:
            warm(p)
        out["rewarm_s"] = r1(time.monotonic() - t)
        out["resident_final"] = {os.path.basename(p): resident_fraction(p) for p in files}
    out["runs"] = runs
    for r in runs:
        C.add(f"{r['label']} exit code 0", r["exit_code"] == 0, r["exit_code"])
        C.add(f"{r['label']} exit after SIGINT (s)", r["exit_after_sigint_s"] is not None, r["exit_after_sigint_s"])
    return {"result": out, "checks": C.items, "ok": C.ok}


# ---------------------------------------------------------------------------------------------------------

async def amain(args: argparse.Namespace) -> int:
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    become_subreaper()
    llm = FakeLLM().start()
    S = Server(args, llm)
    results: dict[str, Any] = {"cases": {}, "server": args.srv,
                               "server_sha1": subprocess.run(["sha1sum", args.srv], capture_output=True,
                                                             text=True).stdout.split()[:1]}
    shared = [c for c in cases if c in ("d", "e1", "e2", "e3", "b1", "b2", "b3", "b4", "a", "c")]
    try:
        if shared:
            S.start()
            results["shared_server"] = {"ready_ms": S.ready_ms, "log": str(S.log), "start_out": S.start_out}
            raw_a: Raw | None = None
            sid_a = ""
            for c in shared:
                log(f"=== case {c}")
                if c == "d":
                    results["cases"][c] = await case_d(S)
                elif c in ("e1", "e2"):
                    results["cases"][c] = await case_e(S, stalled=(c == "e2"))
                elif c in ("b1", "b2", "b3"):
                    results["cases"][c] = await case_b(S, {"b1": "noping", "b2": "silent", "b3": "stall"}[c])
                elif c in ("e3", "b4"):
                    results["cases"][c] = await case_stall(S, supersede=(c == "e3"))
                elif c == "a":
                    results["cases"][c], raw_a = await case_a(S, args.idle_s)
                    sid_a = results["cases"][c]["result"]["session"]
                elif c == "c":
                    if raw_a is None:
                        raw_a = await Raw.connect("c-live", S.port, device="tc-c")
                        sid_a = (await raw_create(raw_a))["session"]["id"]
                    results["cases"][c] = await case_c(S, raw_a, sid_a)
            if S.running():
                await S.stop()
            if S.log:
                tok, key = secret_counts(S.log, Path(args.env_file))
                results["shared_server"]["log_secret_lines"] = {"token": tok, "llm_key": key}
                if not tok and not key:
                    dst = out_dir / f"server_shared_{S.log.name}"
                    dst.write_bytes(S.log.read_bytes())
                    results["shared_server"]["log_copy"] = str(dst)
        if "f" in cases:
            results["cases"]["f"] = {"reps": []}
            for rep in range(1, args.reps + 1):
                log(f"=== case f rep {rep}")
                r = await case_f(S, llm, rep)
                results["cases"]["f"]["reps"].append(r)
                if S.log:
                    tok, key = secret_counts(S.log, Path(args.env_file))
                    r["result"]["log_secret_lines"] = {"token": tok, "llm_key": key}
                    if not tok and not key:
                        dst = out_dir / f"server_f{rep}_{S.log.name}"
                        dst.write_bytes(S.log.read_bytes())
                        r["result"]["log_copy"] = str(dst)
            results["cases"]["f"]["ok"] = all(r["ok"] for r in results["cases"]["f"]["reps"])
        if "g" in cases:
            log("=== case g")
            results["cases"]["g"] = await case_g(S, args)
    finally:
        if S.running():
            log("cleanup: stopping the server")
            try:
                if S._proc is not None:
                    os.kill(S.pid, signal.SIGINT)
                    await asyncio.to_thread(S._done.wait, 30)
                else:
                    await S.stop()
            except Exception as e:  # noqa: BLE001
                log(f"cleanup failed: {e!r}")
        llm.stop()
        (out_dir / f"results_{'_'.join(cases)}.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n==== summary")
    all_ok = True
    for name, r in results["cases"].items():
        ok = r.get("ok")
        all_ok = all_ok and bool(ok)
        print(f"{name}: {'ok' if ok else 'FAILED'}")
        for item in r.get("checks", []):
            print(f"   {'PASS' if item['ok'] else 'FAIL'} {item['check']}: {item['detail']}")
        for rep in r.get("reps", []):
            for item in rep.get("checks", []):
                print(f"   rep {rep['result']['rep']}: {'PASS' if item['ok'] else 'FAIL'} {item['check']}: {item['detail']}")
    return 0 if all_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default="d,e1,e2,b1,b2,b3,a,c")
    ap.add_argument("--out", default=str(ROOT / "var/bench/phase9/p3_int/transport"))
    ap.add_argument("--idle-s", type=float, default=330.0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--g-frac", type=float, default=0.4, help="g1/g2: SIGINT this fraction into the cold load step")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "18933")))
    ap.add_argument("--run-dir", default=os.environ.get("RUN", os.path.expanduser("~/work/p3/transport")))
    ap.add_argument("--inner-lock", default=os.environ.get("LOCK", os.path.expanduser("~/work/p3/transport-inner.lock")))
    ap.add_argument("--srv", default=os.environ.get("SRV", os.path.expanduser("~/build/echobridge/echobridge-server")))
    ap.add_argument("--env-file", default=os.environ.get("ENV_FILE", os.path.expanduser("~/.config/echobridge/echobridge.env")))
    args = ap.parse_args()
    lock_fd = int(os.environ.get("LOCK_FD", "0"))
    shared_lock = os.path.realpath(os.path.expanduser("~/work/p3/gpu.lock"))
    try:
        held = lock_fd > 0 and os.path.realpath(os.readlink(f"/proc/self/fd/{lock_fd}")) == shared_lock
    except OSError:
        held = False
    if not held:
        print(f"refusing: LOCK_FD must name an fd open on {shared_lock} that the caller holds with flock", file=sys.stderr)
        return 2
    if os.path.realpath(args.inner_lock) == shared_lock:
        print("refusing: LOCK (the inner lock for phase9_gateway.sh start) must not be the shared GPU lock", file=sys.stderr)
        return 2
    if not (os.path.isfile(args.srv) and os.access(args.srv, os.X_OK)):
        print(f"refusing: no C++ server binary {args.srv}", file=sys.stderr)
        return 2
    args.pass_fds = (lock_fd,)
    Path(args.run_dir).mkdir(parents=True, exist_ok=True)
    return asyncio.run(amain(args))


if __name__ == "__main__":
    sys.exit(main())
