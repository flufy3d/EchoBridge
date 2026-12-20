#!/usr/bin/env python3
"""TTS-failure path of the C++ gateway against the Python reference (review-fix step, findings P1/F1, P2, P3).

Plan v3 §4.8.10 / §4.8.12; Python session.py:1242-1327 (_stream_speech, _drain_source), :1329-1441
(_run_deepseek_turn).  Python awaits each clause's synthesis inline, so TtsUnavailableError is raised at the
failing clause; _drain_source then reads the LLM for up to TTS_FAILURE_DRAIN_S without emitting deltas and
swallows an LLM error; output_text.done{full}, the assistant entry, response.done{failed, tts_unavailable}.
A response.cancel cancels the task: _drain_source re-raises CancelledError, so nothing is written.

One C++ server with ECHOBRIDGE_FAULT_INJECT=tts_fail (every session TTS job fails at once) and
LLM_SPECULATIVE=0 (one chat request per turn).  Each scenario is a fresh session: turn 1 fails in TTS (the
scenario's LLM reply), turn 2 ("好的。") shows the history the gateway sends.  Expected (Python):

  failed           no cancel, slow reply: text.done{drained text}, done{failed, tts_unavailable};
                   turn 2 = [system, user, assistant, user]                                 (control)
  cancel_drain_*   response.cancel inside the 2 s drain: response.canceled, nothing else for the id;
                   turn 2 = [system, user, user]                                            (P1/F1)
  llm_drop         "你好呀朋友，" then the upstream drops: text.done "你好呀朋友，",
                   done{failed, tts_unavailable}, assistant "你好呀朋友，" in history        (P2)
  stall            "你好呀朋友，" then 5 s of silence: done{failed, tts_unavailable} ~2 s after the
                   failure (the drain bound), text.done "你好呀朋友，" without the late text   (P3)

Never starts the Python gateway: refuses unless ECHOBRIDGE_BB_CMD names an executable.  Run from the repo root
with PYTHONPATH=. under flock ~/work/p3/gpu.lock (var/bench/phase9/p3_int/review_gpu_run.sh does both):

  ECHOBRIDGE_BB_CMD=~/build/echobridge/echobridge-server PYTHONPATH=. python scripts/tts_failure_check.py \
      --out var/bench/phase9/p3_int/review-fix/tts_failure_check.json [--reps 1]

Exit 0 iff every scenario met its expectation.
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

from tests.blackbox.harness import FakeLLM, Gateway, RecordedRequest, Reply, Ws, load_pcm16k, user_turn_of

ASR_DONE = "conversation.item.input_audio_transcription.completed"
QUESTION = load_pcm16k("blackbox-audio/question.wav")
LONG = "这是一段很长的回答，用来保证取消的时候回复还在进行当中。" * 3
DRAIN_S = 2.0  # TTS_FAILURE_DRAIN_S default (config.py)


def ev_row(e: Any, t0: float) -> dict[str, Any]:
    d = e.data
    row: dict[str, Any] = {"t_ms": round((e.t - t0) * 1000.0, 1), "type": e.type}
    if e.type == "response.output_text.delta":
        row["delta"] = d.get("delta")
    elif e.type == "response.output_text.done":
        row["text"] = d.get("text")
    elif e.type == "response.done":
        row["status"], row["reason"] = d.get("status"), d.get("reason")
    return row


async def turn(llm: FakeLLM, gw: Gateway, reply: Reply, cancel: tuple[str, float] | None) -> dict[str, Any]:
    """cancel: ("after_quiet", d) = d s after the deltas stopped for 0.4 s (the drain is running then);
    ("after_first", d) = d s after the first delta."""

    def route(req: RecordedRequest) -> Reply:
        return reply if user_turn_of(req) == 1 else Reply(text="好的。")

    llm.reset(route)
    start = len(llm.chat_requests())
    ws = await Ws.connect(gw)
    try:
        await ws.session_create()
        n = ws.index()
        await ws.say(QUESTION)
        await ws.wait_for(ASR_DONE, after=n, timeout=30)
        d1 = await ws.wait_for("response.output_text.delta", after=n, timeout=30)
        rid = d1.data.get("response_id")
        t0 = d1.t
        out: dict[str, Any] = {"rid": rid}
        if cancel is not None:
            kind, d = cancel
            if kind == "after_quiet":
                last, t_q = -1, time.monotonic()
                while time.monotonic() - t_q < 0.4:
                    k = len([e for e in ws.events[n:] if e.type == "response.output_text.delta"])
                    if k != last:
                        last, t_q = k, time.monotonic()
                    await asyncio.sleep(0.02)
                await asyncio.sleep(d)
            else:  # d s after the first delta arrived (the waits above may have returned later)
                await asyncio.sleep(max(0.0, d - (time.monotonic() - t0)))
            t_cancel = await ws.send({"type": "response.cancel", "response_id": rid})
            out["cancel_at_ms"] = round((t_cancel - t0) * 1000.0, 1)
        end = await ws.wait_for(("response.done", "response.canceled"), after=n, timeout=40,
                                where=lambda x: x.get("response_id") == rid)
        out["end"] = end.type
        out["end_ms"] = round((end.t - t0) * 1000.0, 1)
        await ws.quiet(DRAIN_S + 1.5)  # past the drain and the reply's last chunk
        evs = [e for e in ws.events[n:] if e.type.startswith("response.") and e.data.get("response_id") == rid
               and e.type not in ("response.output_audio.delta",)]
        out["events"] = [ev_row(e, t0) for e in evs]
        out["after_end"] = [e.type for e in ws.events[ws.events.index(end) + 1:] if e.data.get("response_id") == rid]
        m = ws.index()
        await ws.say(QUESTION)
        await ws.wait_for(ASR_DONE, after=m, timeout=30)
        await ws.wait_done(after=m, timeout=60)
        reqs = llm.chat_requests()[start:]
        req2 = [r for r in reqs if user_turn_of(r) == 2][-1]
        out["turn1_requests_aborted"] = [r.aborted for r in reqs if user_turn_of(r) == 1]
        out["turn2_roles"] = [x.get("role") for x in req2.messages]
        out["turn2_assistant"] = [x.get("content") for x in req2.messages if x.get("role") == "assistant"]
        out["turn2_tool_messages"] = sum(1 for x in req2.messages if x.get("role") == "tool")
        return out
    finally:
        await ws.close()


def check(name: str, r: dict[str, Any]) -> list[str]:
    bad: list[str] = []
    types = [e["type"] for e in r["events"]]
    done = [e for e in r["events"] if e["type"] == "response.done"]
    tdone = [e for e in r["events"] if e["type"] == "response.output_text.done"]
    if name.startswith("cancel"):
        if r["end"] != "response.canceled":
            bad.append(f"terminal {r['end']} (want response.canceled)")
        if tdone or done:
            bad.append(f"text.done/done after a cancel: {types}")
        if r["turn2_roles"] != ["system", "user", "user"]:
            bad.append(f"turn-2 roles {r['turn2_roles']} (want system,user,user)")
        if r["turn2_tool_messages"]:
            bad.append("tool messages in history")
        return bad
    if r["end"] != "response.done" or not done or (done[0]["status"], done[0]["reason"]) != ("failed", "tts_unavailable"):
        bad.append(f"terminal {r['end']} {done} (want done{{failed, tts_unavailable}})")
    if len(tdone) != 1:
        bad.append(f"{len(tdone)} output_text.done (want 1)")
    elif tdone[0]["t_ms"] > (done[0]["t_ms"] if done else 1e9):
        bad.append("text.done after response.done")
    if r["after_end"]:
        bad.append(f"events after the terminal: {r['after_end']}")
    if r["turn2_roles"] != ["system", "user", "assistant", "user"]:
        bad.append(f"turn-2 roles {r['turn2_roles']} (want system,user,assistant,user)")
    text = tdone[0]["text"] if tdone else None
    hist = r["turn2_assistant"][0] if r["turn2_assistant"] else None
    if text is not None and hist != text.strip():
        bad.append(f"history {hist!r} != text.done {text!r}")
    if name == "llm_drop":
        if text != "你好呀朋友，":
            bad.append(f"text.done {text!r} (want '你好呀朋友，')")
    if name == "stall":
        if text != "你好呀朋友，":
            bad.append(f"text.done {text!r} (want '你好呀朋友，': the late text is past the drain)")
        # the failure is immediate under tts_fail: done at the drain bound after the first delta
        if not (DRAIN_S * 1000 - 100 <= r["end_ms"] <= DRAIN_S * 1000 + 700):
            bad.append(f"done at {r['end_ms']} ms after the first delta (want {DRAIN_S:.1f} s +0.7/-0.1)")
        if r["turn1_requests_aborted"] != [True]:
            bad.append(f"turn-1 request aborted {r['turn1_requests_aborted']} (the drain ends the stream)")
    if name == "failed":
        if not text or len(text) < 10:
            bad.append(f"text.done {text!r} too short for the drained reply")
    return bad


SCENARIOS: list[tuple[str, Reply, tuple[str, float] | None]] = [
    ("failed", Reply(text=LONG, chunk_delay_s=0.15), None),
    ("cancel_drain_0.0", Reply(text=LONG, chunk_delay_s=0.15), ("after_quiet", 0.0)),
    ("cancel_drain_0.3", Reply(text=LONG, chunk_delay_s=0.15), ("after_quiet", 0.3)),
    ("cancel_drain_0.8", Reply(text=LONG, chunk_delay_s=0.15), ("after_quiet", 0.8)),
    ("cancel_drain_1.2", Reply(text=LONG, chunk_delay_s=0.15), ("after_quiet", 1.2)),
    ("cancel_first_1.5", Reply(chunks=[("你好呀朋友，", 0.6), ("我在这里", 3.0), ("呢。", 0.0)]), ("after_first", 1.5)),
    ("cancel_first_1.0", Reply(chunks=[("你好呀朋友，", 3.0), ("我在这里", 0.0)]), ("after_first", 1.0)),
    ("llm_drop", Reply(chunks=[("你好呀朋友，", 0.5), ("", 0.0)], close_mid_stream=True), None),
    ("stall", Reply(chunks=[("你好呀朋友，", 5.0), ("我在这里。", 0.0)]), None),
]


async def main_async(a: argparse.Namespace) -> int:
    cmd = os.environ.get("ECHOBRIDGE_BB_CMD", "").strip()
    if not cmd or not os.access(os.path.expanduser(shlex.split(cmd)[0]), os.X_OK):
        print("refusing: ECHOBRIDGE_BB_CMD must name the C++ server binary", file=sys.stderr)
        return 2
    rows: list[dict[str, Any]] = []
    llm = FakeLLM().start()
    try:
        gw = Gateway(llm, {"ECHOBRIDGE_FAULT_INJECT": "tts_fail", "ECHOBRIDGE_LLM_SPECULATIVE": "0"}).start()
        try:
            if gw.fault_inject() != "tts_fail":
                print("refusing: the server does not report FAULT_INJECT=tts_fail", file=sys.stderr)
                return 2
            for rep in range(a.reps):
                for name, reply, cancel in SCENARIOS:
                    if a.only and name not in a.only.split(","):
                        continue
                    r = await turn(llm, gw, reply, cancel)
                    r["scenario"], r["rep"] = name, rep
                    r["problems"] = check(name, r)
                    rows.append(r)
                    print(json.dumps({k: r[k] for k in ("scenario", "rep", "end", "end_ms", "turn2_roles", "problems")},
                                     ensure_ascii=False), flush=True)
        finally:
            gw.stop()
    finally:
        llm.stop()
    failed = [r["scenario"] for r in rows if r["problems"]]
    out = {"gateway_log": str(gw.log_path), "scenarios": len(rows), "failed": failed, "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"tts_failure_check": "pass" if not failed else "FAIL", "scenarios": len(rows),
                      "failed": failed, "log": str(gw.log_path)}, ensure_ascii=False))
    return 0 if not failed and rows else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--only", default="")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
