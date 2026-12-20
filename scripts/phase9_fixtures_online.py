#!/usr/bin/env python3
"""PHASE9 Phase 3, plan v3 §9 step 6: the online 3-fixture check (R5; VAD review R1).

Sends thanks.wav, stop_tingyixia.wav and hotword.wav over real WS sessions to the C++ gateway, the way the
black-box harness does (tests/blackbox/harness.py: ``Ws.session_create`` with the app's default session,
``Ws.say`` = 20 ms real-time frames then 900 ms of silence), each in a fresh session (VAD reset at create) after
``lead`` ms of leading silence, so a lead here is the same alignment as a lead of the offline check
(``vad_parity.py fixtures-dump``, p3_vad REPORT §Gate 4).  Passes:

  idle      default gateway (deployment env file + the harness's fixed keys), each fixture at every lead
  hotsess   the hotword fixture with the session hotwords ["溟月", "小鲸鱼"] (event-level extension), lead 0
  duplex    full duplex: a long greeting plays, then stop_tingyixia at every lead (playback on in the VAD)
  plain     a gateway with ECHOBRIDGE_ASR_HOTWORDS='' (plan §7.1 precondition: no 溟月 in the hotword
            fixture), the hotword fixture at every lead, then once with the session hotwords

The gateway is started by the harness's own ``Gateway`` class (env file through ``read_env_file``, the
KEY=rest parser; nothing is printed from it) against an in-process ``FakeLLM``.  One server at a time: run it
under ``flock ~/work/p3/gpu.lock`` (``scripts/phase9_gateway.sh fixtures online`` does).  No transcript check
changes any exit code: the script reports; the caller judges (R5).

  ECHOBRIDGE_BB_CMD=~/build/echobridge/echobridge-server PYTHONPATH=. python scripts/phase9_fixtures_online.py \
      --out var/bench/phase9/p3_int/fixtures_online [--leads 0,40,100,120]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from tests.blackbox.harness import (
    FakeLLM,
    Gateway,
    Reply,
    Ws,
    default_extension,
    default_session,
    load_pcm16k,
    silence,
)

STARTED = "conversation.item.input_audio_transcription.started"
COMPLETED = "conversation.item.input_audio_transcription.completed"
FAILED = "conversation.item.input_audio_transcription.failed"

FIXTURES = {
    "thanks": "blackbox-audio/thanks.wav",
    "stop_tingyixia": "blackbox-audio/stop_tingyixia.wav",
    "hotword": "blackbox-audio/hotword.wav",
}
# test_cancel_duplex_stop.py:133-142
LONG_GREETING = (
    "从前有一座山，山上有一座庙，庙里住着一个老和尚和一个小和尚。"
    "每天傍晚，老和尚都会坐在门口，给小和尚讲一个很长很长的故事。"
)
LONG_ANSWER = "这是一段很长的回答，用来保证取消的时候回复还在进行当中。" * 4
SESSION_HOTWORDS = {"asr": {"extra": {"hotwords": ["溟月", "小鲸鱼"]}}}


def norm(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text or "")


def verdict(fixture: str, transcript: str | None, hot: bool | None) -> str:
    """The step-4 rule (plan §9 step 4): the text the black-box tests expect.  hot: True = session hotwords
    with 溟月, False = no hotwords at all (ASR_HOTWORDS=''), None = the deployment env's default hotwords
    (value not read here): only 你还记得 is checked and the presence of 溟月 is reported."""
    if transcript is None:
        return "no-transcript"
    t = norm(transcript)
    if fixture == "thanks":
        return "ok" if "谢谢你" in t else "WRONG"
    if fixture == "stop_tingyixia":
        return "ok" if "停一下" in t else "WRONG"
    if "你还记得" not in t:
        return "WRONG"
    if hot is None:
        return "ok(溟月)" if "溟月" in transcript else "ok(no 溟月)"
    if hot:
        return "ok" if "溟月" in transcript else "WRONG(no 溟月)"
    return "ok" if "溟月" not in transcript else "WRONG(溟月 without hotwords)"


def brief(ev: dict[str, Any]) -> dict[str, Any]:
    keep = ("type", "item_id", "transcript", "language", "error", "status", "reason", "response_id")
    out = {k: ev[k] for k in keep if k in ev}
    if ev.get("type") == "response.done" and isinstance(ev.get("response"), dict):
        out["status"] = ev["response"].get("status", out.get("status"))
    return out


def summarize(ws: Ws, n: int, t_last: float) -> dict[str, Any]:
    """Events after index n, with audio deltas folded into a count."""
    events: list[dict[str, Any]] = []
    deltas = 0
    for e in ws.events[n:]:
        if e.type in ("response.output_audio.delta", "response.output_text.delta"):
            deltas += 1
            if events and events[-1].get("type") == e.type + "*":
                events[-1]["n"] += 1
            else:
                events.append({"type": e.type + "*", "n": 1, "t_ms": round((e.t - t_last) * 1000)})
            continue
        b = brief(e.data)
        b["t_ms"] = round((e.t - t_last) * 1000)  # relative to the last speech frame
        events.append(b)
    return {"events": events}


async def wait_any(ws: Ws, types: tuple[str, ...], after: int, timeout: float) -> Any:
    try:
        return await ws.wait_for(types, after=after, timeout=timeout)
    except TimeoutError:
        return None


async def idle_trial(gw: Gateway, llm: FakeLLM, fixture: str, lead: int, extension: Any = None,
                     hot: bool | None = None) -> dict[str, Any]:
    llm.reset(Reply(text="好的。"))
    ws = await Ws.connect(gw)
    try:
        if extension is None:
            await ws.session_create()
        else:
            await ws.session_create(extension=extension)
        await asyncio.sleep(0.3)
        n = ws.index()
        audio = silence(lead) + load_pcm16k(FIXTURES[fixture])
        t_last = await ws.say(audio, 900)
        term = await wait_any(ws, (COMPLETED, FAILED), n, 30 if ws.of_type(STARTED) else 3)
        transcript = None
        if term is not None and term.type == COMPLETED:
            transcript = term.data.get("transcript")
            await wait_any(ws, ("response.done", "response.canceled"), n, 60)
        await ws.quiet(1.0)
        rec = summarize(ws, n, t_last)
        rec.update(pass_="hotsess" if hot else "idle", fixture=fixture, lead_ms=lead, transcript=transcript,
                   terminal=None if term is None else term.type.rsplit(".", 1)[-1],
                   error=None if term is None else term.data.get("error"),
                   verdict=verdict(fixture, transcript, hot),
                   chat_requests=[r.last_user_text() for r in llm.chat_requests()])
        return rec
    finally:
        await ws.close()
        await asyncio.sleep(0.3)


async def duplex_trial(gw: Gateway, llm: FakeLLM, lead: int) -> dict[str, Any]:
    llm.reset(Reply(text=LONG_ANSWER, chunk_delay_s=0.15))
    ws = await Ws.connect(gw)
    try:
        ext = default_extension()
        ext["audio"] = {"input": {"full_duplex": True}}
        await ws.session_create(extension=ext)
        await asyncio.sleep(0.3)
        g = ws.index()
        await ws.send({"type": "speech_text_buffer.commit", "text": LONG_GREETING})
        started = await ws.wait_for("response.output_audio.started", after=g, timeout=45)
        gid = started.data.get("response_id")
        n = ws.index()
        audio = silence(lead) + load_pcm16k(FIXTURES["stop_tingyixia"])
        t_last = await ws.say(audio, 900)
        term = await wait_any(ws, (COMPLETED, FAILED), n, 30)
        await ws.quiet(2.0)
        transcript = None if term is None or term.type != COMPLETED else term.data.get("transcript")
        rec = summarize(ws, n, t_last)
        canceled = [e for e in ws.events[n:] if e.type == "response.canceled"]
        greeting_done = [e for e in ws.events[n:] if e.type == "response.done" and e.data.get("response_id") == gid]
        rec.update(pass_="duplex", fixture="stop_tingyixia", lead_ms=lead, transcript=transcript,
                   terminal=None if term is None else term.type.rsplit(".", 1)[-1],
                   error=None if term is None else term.data.get("error"),
                   verdict=verdict("stop_tingyixia", transcript, False),
                   greeting_id=gid, greeting_canceled=bool(canceled),
                   canceled_after_last_speech_ms=round((canceled[0].t - t_last) * 1000) if canceled else None,
                   greeting_completed=bool(greeting_done),
                   answered_chat=[r.last_user_text() for r in llm.chat_requests() if not r.aborted])
        return rec
    finally:
        await ws.close()
        await asyncio.sleep(0.3)


def line(rec: dict[str, Any]) -> str:
    kinds = [e["type"].replace("conversation.item.input_audio_transcription.", "asr.")
             .replace("response.output_", "out.") + (f"x{e['n']}" if "n" in e else "")
             + (f"({e['status']})" if e.get("status") else "") for e in rec["events"]]
    extra = ""
    if rec["pass_"] == "duplex":
        extra = f" canceled={rec['greeting_canceled']}@{rec['canceled_after_last_speech_ms']}ms"
    return (f"{rec['pass_']:8s} {rec['fixture']:15s} lead={rec['lead_ms']:4d}  {rec['verdict']:12s} "
            f"terminal={rec['terminal']} transcript={rec['transcript']!r} error={rec['error']}{extra}\n"
            f"         events: {' '.join(kinds)}")


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="var/bench/phase9/p3_int/fixtures_online")
    ap.add_argument("--leads", default="0,40,100,120")
    ap.add_argument("--passes", default="idle,hotsess,duplex,plain")
    args = ap.parse_args()
    if not os.environ.get("ECHOBRIDGE_BB_CMD", "").strip():
        print("set ECHOBRIDGE_BB_CMD to the server binary", file=sys.stderr)
        return 2
    leads = [int(x) for x in args.leads.split(",") if x.strip()]
    passes = set(args.passes.split(","))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    logs: list[str] = []
    llm = FakeLLM().start()

    def emit(rec: dict[str, Any]) -> None:
        records.append(rec)
        print(line(rec), flush=True)

    try:
        if passes & {"idle", "hotsess", "duplex"}:
            gw = Gateway(llm).start()
            logs.append(str(gw.log_path))
            try:
                if "idle" in passes:
                    for fixture in FIXTURES:
                        for lead in leads:
                            emit(await idle_trial(gw, llm, fixture, lead))
                if "hotsess" in passes:
                    emit(await idle_trial(gw, llm, "hotword", 0, extension=SESSION_HOTWORDS, hot=True))
                if "duplex" in passes:
                    for lead in leads:
                        emit(await duplex_trial(gw, llm, lead))
            finally:
                gw.stop()
        if "plain" in passes:
            gw = Gateway(llm, {"ECHOBRIDGE_ASR_HOTWORDS": ""}).start()
            logs.append(str(gw.log_path))
            try:
                for lead in leads:
                    rec = await idle_trial(gw, llm, "hotword", lead, hot=False)
                    rec["pass_"] = "plain"
                    emit(rec)
                rec = await idle_trial(gw, llm, "hotword", 0, extension=SESSION_HOTWORDS, hot=True)
                rec["pass_"] = "plain+hot"
                emit(rec)
            finally:
                gw.stop()
    finally:
        llm.stop()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = out / f"fixtures_online-{stamp}.json"
    path.write_text(json.dumps({"leads": leads, "gateway_logs": logs, "trials": records}, ensure_ascii=False,
                               indent=1), encoding="utf-8")
    print(f"wrote {path}; gateway logs: {' '.join(logs)}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
