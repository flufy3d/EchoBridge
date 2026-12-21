#!/usr/bin/env python3
"""Cross-session voice memory acceptance test for EchoBridge + MemKernel v1.0.0.

End-to-end real voice pipeline across a real server process restart:
  1. Synthesizes 16 kHz Mandarin speech WAVs (cached) using EchoBridge's own TTS.
  2. Process #1 (fresh .npz store): runs 8 real voice turns telling the assistant
     concrete personal facts (including 1 preference update / SUPERSEDE), then
     gracefully shuts down (CTRL_BREAK / SIGINT) so MemKernel flushes & saves .npz.
  3. Verifies mk_store_verify_invariants on the saved .npz snapshot.
  4. Process #2 (restarted server loading the saved .npz, empty WS history):
     asks 8 real voice questions (7 recall/update + 1 unmentioned abstention),
     scores accuracy, and classifies any failure cause (ASR vs recall vs LLM).
"""

from __future__ import annotations

import argparse
import array
import asyncio
import base64
import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

import websockets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.soak_1h import verify_memkernel_invariants  # noqa: E402

TELL_TURNS: list[tuple[str, str]] = [
    ("tell_01_name", "你好，我叫陈明远，现在住在上海浦东。"),
    ("tell_02_cat", "我家养了一只叫泡芙的橘猫，每天晚上八点喂猫粮。"),
    ("tell_03_allergy", "提醒你记住，我对花生严重过敏，点餐一定不能有花生。"),
    ("tell_04_coffee_old", "我平时早上喜欢喝热拿铁咖啡。"),
    ("tell_05_sport", "我每周三晚上八点都会去世纪公园的羽毛球馆打球。"),
    ("tell_06_coffee_new", "我最近医生让控糖，现在早上改喝冰美式咖啡，不喝热拿铁了。"),
    ("tell_07_project", "我最近在做一个叫星河的开源项目，本地测试端口是五四三二一。"),
    ("tell_08_trip", "下个月十五号我打算坐高铁去杭州西湖玩两天。"),
]

ASK_TURNS: list[dict[str, Any]] = [
    {
        "id": "ask_01_name",
        "text": "你还记得我叫什么名字，住在哪个城市吗？",
        "must_any_groups": [["陈明远"], ["上海", "浦东"]],
        "kind": "fact",
    },
    {
        "id": "ask_02_cat",
        "text": "我家养的猫叫什么名字，几点喂猫粮？",
        "must_any_groups": [["泡芙"], ["八点", "8点", "20点", "晚上八", "晚八"]],
        "kind": "fact",
    },
    {
        "id": "ask_03_allergy",
        "text": "我对什么食物过敏，点餐要注意什么？",
        "must_any_groups": [["花生"]],
        "kind": "fact",
    },
    {
        "id": "ask_04_coffee_updated",
        "text": "我现在早上一般喝什么咖啡？",
        "must_any_groups": [["美式", "冰美式"]],
        "kind": "update",
    },
    {
        "id": "ask_05_sport",
        "text": "我每周三晚上有什么固定安排，在哪里？",
        "must_any_groups": [["羽毛球"], ["世纪公园"]],
        "kind": "fact",
    },
    {
        "id": "ask_06_project",
        "text": "我最近做的星河项目，本地测试端口是多少？",
        "must_any_groups": [["54321", "五四三二一"]],
        "kind": "fact",
    },
    {
        "id": "ask_07_trip",
        "text": "我下个月十五号打算去哪儿玩，怎么去？",
        "must_any_groups": [["杭州", "西湖"], ["高铁"]],
        "kind": "fact",
    },
    {
        "id": "ask_08_unmentioned",
        "text": "我之前有没有告诉你我喜欢吃榴莲？",
        "must_any_groups": [["没有", "没提", "没说", "不清楚", "不知道", "未提", "并未", "没告诉"]],
        "kind": "abstention",
    },
]


def load_token(env_file: str) -> str:
    tok = os.environ.get("ECHOBRIDGE_TOKEN", "").strip()
    if tok:
        return tok
    if env_file and os.path.isfile(env_file):
        for line in Path(env_file).read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line.startswith("ECHOBRIDGE_TOKEN="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("ECHOBRIDGE_TOKEN not found in env or --env-file")


def resample_24k_to_16k(pcm24: bytes) -> bytes:
    src = array.array("h")
    src.frombytes(pcm24[: len(pcm24) - (len(pcm24) % 2)])
    if not src:
        return b""
    n_out = max(1, int(len(src) * 16000 / 24000))
    dst = array.array("h")
    n_src = len(src)
    for i in range(n_out):
        pos = i * 24000.0 / 16000.0
        lo = int(pos)
        hi = min(lo + 1, n_src - 1)
        frac = pos - lo
        val = int(round(src[lo] * (1.0 - frac) + src[hi] * frac))
        dst.append(max(-32768, min(32767, val)))
    return dst.tobytes()


def compress_internal_silences(pcm16: bytes, max_gap_ms: int = 160, rms_thresh: int = 250) -> bytes:
    """Cap internal near-silent pauses inside a synthesized TTS utterance so comma
    pauses (>500 ms) do not prematurely trigger the server's 500 ms VAD endpoint."""
    samples = array.array("h")
    samples.frombytes(pcm16[: len(pcm16) - (len(pcm16) % 2)])
    frame_samples = 320  # 20 ms at 16 kHz
    max_silent_frames = max(1, max_gap_ms // 20)
    out = array.array("h")
    silent_run = 0
    for i in range(0, len(samples), frame_samples):
        frame = samples[i : i + frame_samples]
        if not frame:
            break
        rms = int((sum(x * x for x in frame) / len(frame)) ** 0.5)
        if rms < rms_thresh:
            silent_run += 1
            if silent_run <= max_silent_frames:
                out.extend(frame)
        else:
            silent_run = 0
            out.extend(frame)
    return out.tobytes()


def write_wav_16k(path: Path, pcm16: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm16)


def read_wav_16k(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000
        return wf.readframes(wf.getnframes())


def http_get_json(url: str, timeout: float = 3.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_get_text(url: str, timeout: float = 3.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def start_server(
    cmd: str,
    env_file: str,
    port: int,
    embed_gguf: str,
    rerank_gguf: str,
    store_path: str,
    audit_path: str,
    log_path: Path,
) -> tuple[subprocess.Popen, Any]:
    env = os.environ.copy()
    env["ECHOBRIDGE_BIND"] = "127.0.0.1"
    env["ECHOBRIDGE_PORT"] = str(port)
    env["ECHOBRIDGE_MEMKERNEL_EMBED_GGUF"] = embed_gguf
    env["ECHOBRIDGE_MEMKERNEL_RERANK_GGUF"] = rerank_gguf
    env["ECHOBRIDGE_MEMKERNEL_STORE_PATH"] = store_path
    env["ECHOBRIDGE_MEMKERNEL_AUDIT_PATH"] = audit_path
    env["ECHOBRIDGE_MEMKERNEL_SAVE_INTERVAL_S"] = "600"

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_path, "wb")
    kwargs: dict[str, Any] = {
        "stdout": log_fh,
        "stderr": subprocess.STDOUT,
        "env": env,
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen([cmd, "--env-file", env_file], **kwargs)

    ready_url = f"http://127.0.0.1:{port}/readyz"
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_fh.close()
            raise RuntimeError(f"server exited prematurely rc={proc.returncode}; see {log_path}")
        try:
            data = http_get_json(ready_url, timeout=2.0)
            if data.get("ok"):
                return proc, log_fh
        except Exception:
            pass
        time.sleep(0.5)
    stop_server(proc, log_fh)
    raise RuntimeError(f"server did not become ready within 120s; see {log_path}")


def stop_server(proc: subprocess.Popen, log_fh: Any) -> int | None:
    rc = None
    try:
        if proc.poll() is None:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                os.killpg(proc.pid, signal.SIGINT)
            try:
                rc = proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait(timeout=10)
        else:
            rc = proc.returncode
    finally:
        try:
            log_fh.close()
        except Exception:
            pass
    return rc


async def ws_open(port: int, token: str, device_id: str):
    url = f"ws://127.0.0.1:{port}/echobridge/ws?device_id={device_id}"
    ws = await websockets.connect(
        url,
        additional_headers={"Authorization": f"Bearer {token}", "X-Device-Id": device_id},
        subprotocols=["echobridge"],
        open_timeout=5,
        close_timeout=3,
    )
    await ws.send(
        json.dumps(
            {
                "type": "session.create",
                "event_id": "evt_create",
                "session": {
                    "model": "1.2.6.1",
                    "instructions": "你是一个简洁、准确的中文语音助手。如果记住了用户的事实，请直接明确回答；如果记忆和对话里都没有提到某件事，请直接说不清楚或没有提到，不要编造。",
                    "audio": {
                        "input": {"format": {"type": "pcm", "rate": 16000}},
                        "output": {"format": {"type": "pcm_s16le", "rate": 24000}, "voice": "mingyue_v1"},
                    },
                    "tools": [],
                },
            },
            ensure_ascii=False,
        )
    )
    while True:
        ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
        if ev.get("type") == "session.created":
            return ws
        if ev.get("type") == "error":
            raise RuntimeError(f"session.create error: {ev}")


async def synthesize_wavs_via_server(port: int, token: str, wav_dir: Path, items: list[tuple[str, str]]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    missing = [(k, txt) for k, txt in items if not (wav_dir / f"{k}.wav").is_file()]
    for k, _ in items:
        out[k] = wav_dir / f"{k}.wav"
    if not missing:
        return out

    ws = await ws_open(port, token, "synth-eval")
    try:
        for idx, (k, txt) in enumerate(missing, start=1):
            await ws.send(
                json.dumps(
                    {"type": "speech_text_buffer.commit", "speech_id": f"s_{idx}", "text": txt},
                    ensure_ascii=False,
                )
            )
            pcm24 = bytearray()
            while True:
                ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                t = ev.get("type")
                if t == "response.output_audio.delta":
                    pcm24.extend(base64.b64decode(ev.get("delta", "")))
                elif t == "response.done":
                    break
            body16 = compress_internal_silences(resample_24k_to_16k(bytes(pcm24)))
            pcm16 = b"\x00" * (16000 * 2 // 5) + body16 + b"\x00" * (16000 * 2 // 5)
            write_wav_16k(wav_dir / f"{k}.wav", pcm16)
            print(f"[synth] {idx}/{len(missing)} {k}.wav ({len(pcm16) / 32000.0:.2f}s)", flush=True)
        await ws.send(json.dumps({"type": "session.close", "event_id": "evt_close"}))
    finally:
        await ws.close()
    return out


async def run_voice_turn(ws, pcm16: bytes) -> dict[str, Any]:
    frame_bytes = 640  # 20 ms at 16 kHz mono PCM16
    tail = b"\x00" * (frame_bytes * 50)  # 1000 ms silence to trigger endpoint
    stream = pcm16 + tail

    transcript = ""
    reply_text = ""
    status = ""
    t_asr = 0.0
    t_first_audio = 0.0
    events_done = asyncio.Event()
    errors: list[str] = []

    async def reader():
        nonlocal transcript, reply_text, status, t_asr, t_first_audio
        while True:
            ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=45))
            et = ev.get("type")
            now = time.perf_counter()
            if et == "conversation.item.input_audio_transcription.completed":
                transcript = ev.get("transcript", "")
                t_asr = now
            elif et == "conversation.item.input_audio_transcription.failed":
                errors.append(f"asr_failed: {ev.get('error')}")
                events_done.set()
                return
            elif et == "response.output_audio.started" and not t_first_audio:
                t_first_audio = now
            elif et == "response.output_text.done":
                reply_text = ev.get("text", "")
            elif et == "response.done":
                status = ev.get("status", "")
                events_done.set()
                return
            elif et == "error":
                errors.append(f"ws_error: {ev}")
                events_done.set()
                return

    r_task = asyncio.create_task(reader())
    t0 = time.perf_counter()
    for i in range(0, len(stream), frame_bytes):
        if events_done.is_set():
            break
        chunk = stream[i : i + frame_bytes]
        if len(chunk) < frame_bytes:
            chunk += b"\x00" * (frame_bytes - len(chunk))
        await ws.send(
            json.dumps(
                {"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode("ascii")}
            )
        )
        target = t0 + ((i // frame_bytes) + 1) * 0.02
        delay = target - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)

    await asyncio.wait_for(r_task, timeout=45)
    return {
        "transcript": transcript,
        "reply": reply_text,
        "status": status,
        "first_audio_after_asr_ms": round((t_first_audio - t_asr) * 1000.0, 1) if (t_asr and t_first_audio) else None,
        "errors": errors,
    }


def score_answer(q: dict[str, Any], asr_text: str, reply: str, mk_hits_in_log: int) -> tuple[bool, str]:
    groups = q["must_any_groups"]
    missing_groups = [g for g in groups if not any(kw in reply for kw in g)]
    if not missing_groups:
        return True, "ok"
    # Classify failure cause
    if not asr_text.strip():
        return False, "asr_empty"
    if q["kind"] == "abstention":
        return False, "hallucination_or_no_abstention"
    if mk_hits_in_log == 0:
        return False, f"memory_not_recalled (missing={missing_groups})"
    if q["kind"] == "update" and "拿铁" in reply and "美式" not in reply:
        return False, "stale_superseded_preference"
    return False, f"llm_or_extract_miss (missing={missing_groups}, mk_hits={mk_hits_in_log})"


def parse_mk_hits_from_log(log_path: Path) -> list[dict[str, Any]]:
    rows = []
    if not log_path.is_file():
        return rows
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "preempt response=" in line and "mk_hits=" in line:
            m_hit = re.search(r"mk_hit=(\d+)", line)
            m_hits = re.search(r"mk_hits=(\d+)", line)
            m_ms = re.search(r"mk_recall_ms=([-\d.]+)", line)
            rows.append(
                {
                    "mk_hit": int(m_hit.group(1)) if m_hit else 0,
                    "mk_hits": int(m_hits.group(1)) if m_hits else 0,
                    "mk_recall_ms": float(m_ms.group(1)) if m_ms else -1.0,
                }
            )
    return rows


async def run_test(args: argparse.Namespace) -> dict[str, Any]:
    token = load_token(args.env_file)
    wav_dir = Path(args.wav_dir)
    store_path = Path(args.store_path)
    audit_path = Path(args.store_path + ".audit.jsonl")
    for p in (store_path, Path(str(store_path) + ".epoch"), Path(str(store_path) + ".tmp")):
        if p.exists():
            p.unlink()

    all_items = list(TELL_TURNS) + [(q["id"], q["text"]) for q in ASK_TURNS]

    # ---- Process #1: synthesize eval WAVs (if needed) + run 8 TELL turns + graceful restart ----
    log1 = Path(args.log_dir) / "cross_session_proc1.log"
    proc1, fh1 = start_server(
        args.cmd, args.env_file, args.port, args.embed_gguf, args.rerank_gguf,
        str(store_path), str(audit_path), log1,
    )
    tell_results = []
    try:
        wavs = await synthesize_wavs_via_server(args.port, token, wav_dir, all_items)
        ws = await ws_open(args.port, token, "cross-sess-1")
        try:
            for k, expected_txt in TELL_TURNS:
                res = await run_voice_turn(ws, read_wav_16k(wavs[k]))
                res["id"] = k
                res["expected_text"] = expected_txt
                tell_results.append(res)
                print(f"[S1 {k}] ASR={res['transcript']!r} | A={res['reply']!r} | fa={res['first_audio_after_asr_ms']}ms", flush=True)
                await asyncio.sleep(0.4)
            await ws.send(json.dumps({"type": "session.close", "event_id": "evt_close"}))
        finally:
            await ws.close()
        # Give background extraction worker a moment before graceful shutdown flush
        await asyncio.sleep(2.0)
        readyz_s1 = http_get_json(f"http://127.0.0.1:{args.port}/readyz")
        metrics_s1 = http_get_text(f"http://127.0.0.1:{args.port}/metrics")
    finally:
        rc1 = stop_server(proc1, fh1)

    dll_path = str(Path(args.cmd).resolve().parent / ("memkernel.dll" if os.name == "nt" else "libmemkernel.so"))
    inv_ok, inv_pressure, inv_msg = verify_memkernel_invariants(dll_path, str(store_path))
    print(f"[restart] proc1 rc={rc1} | store_exists={store_path.is_file()} | invariants={inv_ok} ({inv_msg}) | pressure={inv_pressure}", flush=True)

    # ---- Process #2: brand-new process loading persisted .npz, empty WS history ----
    log2 = Path(args.log_dir) / "cross_session_proc2.log"
    proc2, fh2 = start_server(
        args.cmd, args.env_file, args.port, args.embed_gguf, args.rerank_gguf,
        str(store_path), str(audit_path), log2,
    )
    ask_results = []
    try:
        readyz_s2 = http_get_json(f"http://127.0.0.1:{args.port}/readyz")
        ws = await ws_open(args.port, token, "cross-sess-2")
        try:
            for q in ASK_TURNS:
                res = await run_voice_turn(ws, read_wav_16k(wavs[q["id"]]))
                res["id"] = q["id"]
                res["question"] = q["text"]
                res["kind"] = q["kind"]
                ask_results.append(res)
                print(f"[S2 {q['id']}] ASR={res['transcript']!r} | A={res['reply']!r} | fa={res['first_audio_after_asr_ms']}ms", flush=True)
                await asyncio.sleep(0.4)
            await ws.send(json.dumps({"type": "session.close", "event_id": "evt_close"}))
        finally:
            await ws.close()
        metrics_s2 = http_get_text(f"http://127.0.0.1:{args.port}/metrics")
    finally:
        rc2 = stop_server(proc2, fh2)

    s2_mk_rows = parse_mk_hits_from_log(log2)
    correct = 0
    failures = []
    for idx, (q, res) in enumerate(zip(ASK_TURNS, ask_results)):
        mk_info = s2_mk_rows[idx] if idx < len(s2_mk_rows) else {"mk_hit": 0, "mk_hits": 0, "mk_recall_ms": -1.0}
        ok, cause = score_answer(q, res["transcript"], res["reply"], mk_info["mk_hits"])
        res["correct"] = ok
        res["cause"] = cause
        res["mk"] = mk_info
        if ok:
            correct += 1
        else:
            failures.append({"id": q["id"], "question": q["text"], "asr": res["transcript"], "reply": res["reply"], "cause": cause, "mk": mk_info})

    report = {
        "total_questions": len(ASK_TURNS),
        "correct": correct,
        "accuracy": round(correct / len(ASK_TURNS), 4),
        "failures": failures,
        "proc1_rc": rc1,
        "proc2_rc": rc2,
        "snapshot_invariants_ok": inv_ok,
        "snapshot_pressure": inv_pressure,
        "snapshot_invariants_msg": inv_msg,
        "s1_memkernel_readyz": readyz_s1.get("workers", {}).get("memkernel"),
        "s2_memkernel_readyz": readyz_s2.get("workers", {}).get("memkernel"),
        "tell_turns": tell_results,
        "ask_turns": ask_results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== Cross-Session Memory Result: {correct}/{len(ASK_TURNS)} ({report['accuracy']*100:.1f}%) ===", flush=True)
    for f in failures:
        print(f"  FAIL {f['id']}: cause={f['cause']} | asr={f['asr']!r} | reply={f['reply']!r}", flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="EchoBridge + MemKernel cross-session voice memory acceptance test")
    ap.add_argument("--cmd", default=r"E:\Projects\EchoBridge\build\win\echobridge-server.exe")
    ap.add_argument("--env-file", default=r"E:\EchoBridge\config\echobridge.env")
    ap.add_argument("--port", type=int, default=18791)
    ap.add_argument("--embed-gguf", default=r"E:\EchoBridge\models\qwen3-embedding-0.6b-q8_0.gguf")
    ap.add_argument("--rerank-gguf", default=r"E:\EchoBridge\models\qwen3-reranker-0.6b-q8_0.gguf")
    ap.add_argument("--store-path", default=r"E:\EchoBridge\data\cross_session_eval.npz")
    ap.add_argument("--wav-dir", default=r"E:\Projects\EchoBridge\var\bench\memkernel_voice_eval\wavs")
    ap.add_argument("--log-dir", default=r"E:\EchoBridge\logs")
    ap.add_argument("--out", default=r"E:\Projects\EchoBridge\var\bench\memkernel_cross_session.json")
    args = ap.parse_args()
    report = asyncio.run(run_test(args))
    return 0 if report["snapshot_invariants_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
