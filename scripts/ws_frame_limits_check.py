#!/usr/bin/env python3
"""Client frames that stress the C++ gateway's JSON reader (review-fix step, findings R1 and R2).

R1: a value nested 200000 levels deep in session.model / audio.output.voice / a hotwords item / a
speech_id (or in a field nobody reads) used to overflow py_str's recursion and SIGSEGV the whole server.
Now the reader refuses any frame nested deeper than text.h kFrameMaxDepth (1000) and closes it like a
malformed frame (1007, no events; Python's json.loads raises RecursionError past 9997 levels and ends the
session).  A frame exactly at the limit is accepted.
R2: one object with 120000 keys used to stall the reader ~19 s (ordered_json key scan, O(n^2)), holding the
device slot; now a session.close sent right after it takes effect at once.

All cases run against ONE server, which must survive every one of them (/healthz 200 at the end and a normal
session still works).  Never starts the Python gateway: refuses unless ECHOBRIDGE_BB_CMD names an executable.
Run from the repo root with PYTHONPATH=. under flock ~/work/p3/gpu.lock:

  ECHOBRIDGE_BB_CMD=~/build/echobridge/echobridge-server PYTHONPATH=. python scripts/ws_frame_limits_check.py \
      --out var/bench/phase9/p3_int/review-fix/ws_frame_limits.json

Exit 0 iff every case met its expectation.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Any

from tests.blackbox.harness import FakeLLM, Gateway, Ws, default_extension, default_session

LIMIT = 1000  # text.h kFrameMaxDepth
DEEP = 200000
MARK = "\u0000DEEP\u0000"


def nest(depth: int) -> str:
    return "[" * depth + "1" + "]" * depth


def create_with(field: str, depth: int) -> str:
    """session.create with `field` nested `depth` arrays deep.  The frame itself adds its own levels:
    {event {session ...}} = 2, + audio.output for voice = 4, + extension.asr.extra.hotwords[...] = 5."""
    sess = default_session()
    ev: dict[str, Any] = {"type": "session.create", "event_id": "bb_create", "session": sess,
                          "extension": default_extension()}
    if field == "model":
        sess["model"] = MARK
    elif field == "voice":
        sess["audio"]["output"]["voice"] = MARK
    elif field == "hotwords":
        ev["extension"]["asr"]["extra"]["hotwords"] = [MARK]
    elif field == "unused":
        sess["unused_field"] = MARK
    return json.dumps(ev, ensure_ascii=False).replace(json.dumps(MARK), nest(depth))


async def expect_close(ws: Ws, row: dict[str, Any], want_code: int, timeout: float = 8.0) -> None:
    t = time.monotonic()
    try:
        await asyncio.wait_for(ws.closed.wait(), timeout)
    except asyncio.TimeoutError:
        pass
    row["closed"] = ws.closed.is_set()
    row["close_code"] = ws.close_code
    row["close_ms"] = round((time.monotonic() - t) * 1000.0, 1)
    row["events"] = ws.types()[:6]
    if not row["closed"] or ws.close_code != want_code:
        row["problems"].append(f"close {ws.close_code if row['closed'] else 'none'} (want {want_code})")
    allowed = {"session.created", "session.updated"} | ({"session.closed"} if want_code == 1000 else set())
    if [x for x in ws.types() if x not in allowed]:
        row["problems"].append(f"unexpected events {ws.types()[:6]}")


async def case_deep_create(gw: Gateway, field: str, depth: int) -> dict[str, Any]:
    row: dict[str, Any] = {"case": f"deep_{field}_{depth}", "problems": []}
    frame = create_with(field, depth)
    row["bytes"] = len(frame.encode())
    ws = await Ws.connect(gw)
    try:
        await ws.send_raw(frame)
        await expect_close(ws, row, 1007)
        if "session.created" in ws.types():
            row["problems"].append("session.created for a frame past the limit")
    finally:
        await ws.close()
    return row


async def case_at_limit(gw: Gateway, field: str, depth: int, frame_levels: int) -> dict[str, Any]:
    """The whole frame exactly LIMIT levels deep: accepted (session.created), then a clean close."""
    row: dict[str, Any] = {"case": f"limit_{field}_{depth}+{frame_levels}", "problems": []}
    frame = create_with(field, depth)
    row["bytes"] = len(frame.encode())
    ws = await Ws.connect(gw)
    try:
        await ws.send_raw(frame)
        try:
            await ws.wait_for("session.created", timeout=20)
            row["created"] = True
        except Exception as exc:  # noqa: BLE001
            row["created"] = False
            row["problems"].append(f"no session.created at the limit: {exc}")
        await ws.send({"type": "session.close"})
        await expect_close(ws, row, 1000)
    finally:
        await ws.close()
    return row


async def case_deep_speech_id(gw: Gateway, depth: int) -> dict[str, Any]:
    row: dict[str, Any] = {"case": f"deep_speech_id_{depth}", "problems": []}
    ws = await Ws.connect(gw)
    try:
        await ws.session_create()
        frame = json.dumps({"type": "speech_text_buffer.append", "speech_id": MARK, "text": "你好"},
                           ensure_ascii=False).replace(json.dumps(MARK), nest(depth))
        row["bytes"] = len(frame.encode())
        n = ws.index()
        await ws.send_raw(frame)
        await expect_close(ws, row, 1007)
        row["events"] = ws.types()[n:][:6]
    finally:
        await ws.close()
    return row


def wide_frame(n: int) -> str:
    return "{\"type\":\"bb.wide\"" + "".join(f",\"k{i}\":0" for i in range(n)) + "}"


async def case_wide(gw: Gateway, n: int, max_close_s: float) -> dict[str, Any]:
    """After session.created: one frame with n keys, then at once session.close.  The close must take
    effect within max_close_s, and a second device during it gets 1013 only while the slot is held."""
    row: dict[str, Any] = {"case": f"wide_{n}", "problems": []}
    ws = await Ws.connect(gw)
    try:
        await ws.session_create()
        frame = wide_frame(n)
        row["bytes"] = len(frame.encode())
        t0 = time.monotonic()
        await ws.send_raw(frame)
        await ws.send_raw(json.dumps({"type": "session.close"}))
        try:
            await asyncio.wait_for(ws.closed.wait(), 60)
        except asyncio.TimeoutError:
            pass
        row["close_after_s"] = round(time.monotonic() - t0, 3) if ws.closed.is_set() else ">60"
        row["close_code"] = ws.close_code
        if not ws.closed.is_set() or time.monotonic() - t0 > max_close_s:
            row["problems"].append(f"session.close took {row['close_after_s']} s (want <= {max_close_s})")
        if "session.closed" not in ws.types():
            row["problems"].append(f"no session.closed: {ws.types()[-4:]}")
    finally:
        await ws.close()
    # the slot is free again: a second device is accepted
    ws2 = await Ws.connect(gw, query="device_id=bb-wide-other")
    try:
        await ws2.session_create()
        row["second_device_after"] = "created"
    except Exception as exc:  # noqa: BLE001
        row["second_device_after"] = repr(exc)
        row["problems"].append(f"second device not served after the wide frame: {exc}")
    finally:
        await ws2.close()
    return row


async def main_async(a: argparse.Namespace) -> int:
    cmd = os.environ.get("ECHOBRIDGE_BB_CMD", "").strip()
    if not cmd or not os.access(os.path.expanduser(shlex.split(cmd)[0]), os.X_OK):
        print("refusing: ECHOBRIDGE_BB_CMD must name the C++ server binary", file=sys.stderr)
        return 2
    rows: list[dict[str, Any]] = []
    llm = FakeLLM().start()
    try:
        gw = Gateway(llm).start()
        assert gw.proc is not None
        try:
            cases = [
                case_deep_create(gw, "unused", DEEP),
                case_deep_create(gw, "model", DEEP),
                case_deep_create(gw, "voice", DEEP),
                case_deep_create(gw, "hotwords", DEEP),
                case_deep_speech_id(gw, DEEP),
                # the frame's own levels: event + session = 2 (model), + audio + output = 4 (voice)
                case_at_limit(gw, "model", LIMIT - 2, 2),
                case_deep_create(gw, "model", LIMIT - 1),  # 1001 levels in all
                case_at_limit(gw, "voice", LIMIT - 4, 4),
                case_deep_create(gw, "voice", LIMIT - 3),
                case_wide(gw, 120000, 2.0),
                case_wide(gw, a.wide_big, 5.0),
            ]
            for c in cases:
                row = await c
                row["server_alive"] = gw.proc.poll() is None
                if not row["server_alive"]:
                    row["problems"].append(f"server exited {gw.proc.poll()}")
                rows.append(row)
                print(json.dumps({k: row.get(k) for k in ("case", "bytes", "close_code", "close_ms", "close_after_s",
                                                         "problems")}, ensure_ascii=False), flush=True)
                if not row["server_alive"]:
                    break
            final: dict[str, Any] = {"case": "after", "problems": []}
            if gw.proc.poll() is None:
                final["healthz"] = gw.get("/healthz", timeout=3).status_code
                ws = await Ws.connect(gw)
                try:
                    await ws.session_create()
                    final["normal_session"] = "created"
                finally:
                    await ws.close()
                if final["healthz"] != 200:
                    final["problems"].append(f"healthz {final['healthz']}")
            else:
                final["problems"].append("server not alive")
            rows.append(final)
            print(json.dumps(final, ensure_ascii=False), flush=True)
        finally:
            rc = gw.stop()
    finally:
        llm.stop()
    log = gw.log_text() if hasattr(gw, "log_text") else ""
    too_deep_lines = [ln for ln in log.splitlines() if "nested deeper than" in ln]
    failed = [r["case"] for r in rows if r["problems"]]
    out = {"gateway_log": str(gw.log_path), "stop_rc": rc, "too_deep_log_lines": len(too_deep_lines),
           "failed": failed, "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"ws_frame_limits_check": "pass" if not failed else "FAIL", "failed": failed,
                      "too_deep_log_lines": len(too_deep_lines), "stop_rc": rc, "log": str(gw.log_path)}))
    return 0 if not failed else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--wide-big", type=int, default=1000000, help="keys of the second wide frame (~13 MB)")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
