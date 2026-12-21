#!/usr/bin/env python3
"""Continuous high-density E2E soak test (FakeLLM + full 4-model C++ engine).

Drives the EchoBridge C++ server continuously for ``--duration-s`` (default 3600 s)
with a rotating workload that exercises every GPU and CPU path:
  * Normal voice turn (VAD + ASR early/final + Preempt + streaming LLM + TTS + pacer)
  * Slow-upstream preempt turn (Preempt fires first while LLM waits 1.0 s, then seamless continuation)
  * Barge-in / cancel turn (cancels immediately upon first output_audio.delta, records cancel_ms)
  * Multi-hop tool-call turn (FakeLLM emits set_emotion / get_time -> tool result -> TTS reply)
  * Periodic WebSocket reconnect (every N turns, verifies zero per-session resource leak)

Polls whole-card VRAM via nvidia-smi.exe + /healthz RSS + /metrics every ``--sample-s``
(default 10 s), checks the server log for ERROR lines, and writes a JSON report.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.blackbox.harness import (  # noqa: E402
    FakeLLM,
    Gateway,
    RecordedRequest,
    Reply,
    ToolCallSpec,
    Ws,
    hop_of,
    load_pcm16k,
    silence,
)

WAV_FILES = [
    "phase5_question_16k.wav",
    "phase5_turn.wav",
    "phase5_turn3.wav",
    "phase5_turn4.wav",
]

NORMAL_REPLIES = [
    "好的，今天天气挺不错的，出门记得带把伞以防万一。",
    "明白，我已经记下来了，待会儿提醒你处理这件事。",
    "这个想法不错，我们可以先做一个简单的测试，看看效果怎么样再决定下一步。",
    "没问题，现在时间还早，你可以先休息一会儿，不用太着急。",
]

PREEMPT_SLOW_REPLIES = [
    "我仔细想了一下，这个问题其实可以分成两步来解决，第一步先把核心配置对齐，第二步再做完整压测。",
    "查到了，整体状态都很正常，显存和延迟都在预期范围内，可以放心继续推进。",
]

TOOL_FOLLOWUP_REPLIES = [
    "已经帮你切到开心表情啦，现在看起来精神多了。",
    "现在一切就绪，有什么需要随时叫我。",
]

TOOLS = [
    {
        "type": "function",
        "name": "set_emotion",
        "description": "改变表情",
        "parameters": {
            "type": "object",
            "properties": {"emotion": {"type": "string", "enum": ["happy", "sad"]}},
            "required": ["emotion"],
        },
    },
    {
        "type": "function",
        "name": "get_time",
        "description": "获取当前时间",
        "parameters": {"type": "object", "properties": {}},
    },
]

ASR_DONE = "conversation.item.input_audio_transcription.completed"
ASR_FAIL = "conversation.item.input_audio_transcription.failed"
FC_DONE = "response.function_call_arguments.done"


def query_nvidia_smi() -> dict[str, int] | None:
    exe = "nvidia-smi.exe" if os.name == "nt" else "/mnt/c/Windows/System32/nvidia-smi.exe"
    try:
        out = subprocess.check_output(
            [
                exe,
                "--query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
            text=True,
        )
        line = out.strip().splitlines()[0]
        parts = [float(x.strip()) for x in line.split(",")]
        return {
            "vram_used_mib": int(round(parts[0])),
            "vram_free_mib": int(round(parts[1])),
            "gpu_util_pct": int(round(parts[2])),
            "gpu_temp_c": round(parts[3], 1),
        }
    except Exception:
        return None


def parse_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = max(0, math.ceil(p / 100.0 * len(s)) - 1)
    return round(s[idx], 2)


def summarize(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "p50": None, "p95": None, "max": None, "mean": None}
    return {
        "n": len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": round(max(values), 2),
        "mean": round(statistics.mean(values), 2),
    }


def verify_memkernel_invariants(dll_path: str, npz_path: str) -> tuple[bool, float | None, str]:
    """Verify mk_store_verify_invariants on a saved .npz snapshot using pure-CPU no-op callbacks."""
    if not npz_path or not os.path.isfile(npz_path):
        return False, None, f"snapshot missing: {npz_path}"
    try:
        dll_dir = os.path.dirname(os.path.abspath(dll_path))
        if hasattr(os, "add_dll_directory") and dll_dir:
            os.add_dll_directory(dll_dir)
        mk = ctypes.CDLL(dll_path)

        TOK_FN = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
        )
        DETOK_FN = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t,
            ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
        )
        EMB_FN = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p), ctypes.c_size_t,
            ctypes.c_bool, ctypes.c_int32, ctypes.POINTER(ctypes.c_float),
        )
        RER_FN = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_size_t, ctypes.c_char_p, ctypes.POINTER(ctypes.c_float),
        )

        class MkModelProvider(ctypes.Structure):
            _fields_ = [
                ("user_data", ctypes.c_void_p),
                ("tokenize", TOK_FN), ("detokenize", DETOK_FN),
                ("embed", EMB_FN), ("rerank", RER_FN),
                ("borrowed_embed_llama_model", ctypes.c_void_p),
                ("borrowed_rerank_llama_model", ctypes.c_void_p),
                ("embed_gguf_path", ctypes.c_char_p), ("rerank_gguf_path", ctypes.c_char_p),
                ("n_gpu_layers", ctypes.c_int32), ("rerank_chunk_size", ctypes.c_int32),
                ("n_threads", ctypes.c_int32), ("flash_attn", ctypes.c_bool),
            ]

        @TOK_FN
        def _tok(_ud, text, out_ids, max_ids, out_n):
            b = text or b""
            out_n[0] = len(b)
            if out_ids and max_ids >= len(b):
                for i, ch in enumerate(b):
                    out_ids[i] = ch
            return 0

        @DETOK_FN
        def _detok(_ud, ids, n_ids, out_buf, cap, out_len):
            out_len[0] = n_ids
            if out_buf and cap > n_ids:
                for i in range(n_ids):
                    out_buf[i] = ids[i] & 0x7F
                out_buf[n_ids] = 0
            return 0

        @EMB_FN
        def _emb(_ud, _texts, n_texts, _is_q, dim, out_vecs):
            if out_vecs:
                ctypes.memset(out_vecs, 0, n_texts * dim * ctypes.sizeof(ctypes.c_float))
            return 0

        @RER_FN
        def _rer(_ud, _q, _docs, n_docs, _ins, out_scores):
            if out_scores:
                for i in range(n_docs):
                    out_scores[i] = 0.0
            return 0

        mk.mk_last_error.restype = ctypes.c_char_p
        mk.mk_store_pressure.argtypes = [ctypes.c_void_p]
        mk.mk_store_pressure.restype = ctypes.c_double
        mk.mk_store_verify_invariants.argtypes = [ctypes.c_void_p]
        mk.mk_store_verify_invariants.restype = ctypes.c_int
        mk.mk_store_destroy.argtypes = [ctypes.c_void_p]

        prov = MkModelProvider()
        prov.tokenize = _tok
        prov.detokenize = _detok
        prov.embed = _emb
        prov.rerank = _rer
        prov.n_gpu_layers = 0
        prov.rerank_chunk_size = 8
        prov.flash_attn = False

        store = ctypes.c_void_p()
        rc = mk.mk_store_from_file(npz_path.encode("utf-8"), ctypes.byref(prov), None, ctypes.byref(store))
        if rc != 0 or not store.value:
            return False, None, f"mk_store_from_file rc={rc}: {mk.mk_last_error().decode('utf-8', 'replace')}"
        try:
            pressure = float(mk.mk_store_pressure(store))
            rc = mk.mk_store_verify_invariants(store)
            if rc != 0:
                return False, pressure, f"mk_store_verify_invariants rc={rc}: {mk.mk_last_error().decode('utf-8', 'replace')}"
            return True, round(pressure, 4), "ok"
        finally:
            mk.mk_store_destroy(store)
    except Exception as exc:
        return False, None, f"exception: {exc!r}"


def make_memkernel_write_reply(req: RecordedRequest, counter: list[int]) -> Reply:
    """Return a valid provenance-safe MemKernel extraction / sleep / style JSON reply."""
    counter[0] += 1
    k = counter[0]
    body = req.body if isinstance(req.body, dict) else {}
    rf = body.get("response_format") or {}
    schema_name = ((rf.get("json_schema") or {}).get("name") or "") if isinstance(rf, dict) else ""
    msgs = body.get("messages") or []
    user_blob = "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict) and m.get("role") == "user")

    if "tool_ops" in schema_name:
        return Reply(
            text=json.dumps(
                {"ops": [{"entities": ["voice-tool", f"topic-{k % 16}"], "fact": "Tool check completed normally."}]},
                ensure_ascii=False,
            )
        )
    if "sleep" in schema_name:
        ids = [int(x) for x in re.findall(r"\[id=(\d+)\]", user_blob)]
        if len(ids) >= 2 and k % 3 == 0:
            ops = [
                {
                    "op": "DROP",
                    "target_ids": [ids[0]],
                    "owner": "user",
                    "tier": "durable",
                    "entities": [f"topic-{k % 24}", "voice"],
                    "fact": "Duplicate memory removed during sleep.",
                }
            ]
        else:
            ops = []
        return Reply(text=json.dumps({"ops": ops}, ensure_ascii=False))
    if not schema_name and rf == {}:
        # Style focus plain-text summary
        return Reply(text="User prefers concise, natural Chinese voice replies.")

    # Default: memkernel_memory_ops (ADD / occasional SUPERSEDE, strictly zero ungrounded hard literals)
    topics = ["天气", "日程", "咖啡", "音乐", "运动", "阅读", "工作", "出行", "饮食", "睡眠", "电影", "学习"]
    topic = topics[k % len(topics)]
    ids = [int(x) for x in re.findall(r"\[id=(\d+)\]", user_blob)]
    if ids and k % 5 == 0:
        op_obj = {
            "op": "SUPERSEDE",
            "target_ids": [ids[0]],
            "src": "U",
            "owner": "user",
            "tier": "durable",
            "entities": ["用户", topic],
            "fact": f"用户更新了关于{topic}的日常偏好，希望回复保持简短自然。",
            "turn_indices": [0],
        }
    else:
        op_obj = {
            "op": "ADD",
            "target_ids": [],
            "src": "U",
            "owner": "user",
            "tier": "core" if k <= 4 else "durable",
            "entities": ["用户", topic],
            "fact": f"用户在对话中聊到了{topic}相关安排，偏好简短直接的语音答复。",
            "turn_indices": [0],
        }
    return Reply(text=json.dumps({"ops": [op_obj]}, ensure_ascii=False))


async def run_soak(args: argparse.Namespace) -> dict[str, Any]:
    os.environ["ECHOBRIDGE_BB_CMD"] = args.cmd
    if args.env_file:
        os.environ["ECHOBRIDGE_BB_ENV_FILE"] = args.env_file

    clips = [load_pcm16k(w, max_ms=3200) for w in WAV_FILES]
    tail_sil = silence(1000)

    fake_llm = FakeLLM().start()
    mk_write_calls = [0]
    fake_llm.memkernel_handler = lambda req: make_memkernel_write_reply(req, mk_write_calls)

    def wrap_reply(voice_reply: Reply | Any):
        def _route(req: RecordedRequest) -> Reply:
            return voice_reply(req) if callable(voice_reply) else voice_reply
        return _route

    overrides = {
        "ECHOBRIDGE_PREEMPT": "1" if args.preempt else "0",
        "ECHOBRIDGE_LOG_LEVEL": "INFO",
    }
    if args.memkernel_embed:
        overrides["ECHOBRIDGE_MEMKERNEL_EMBED_GGUF"] = args.memkernel_embed
    if args.memkernel_rerank:
        overrides["ECHOBRIDGE_MEMKERNEL_RERANK_GGUF"] = args.memkernel_rerank
    if args.memkernel_store:
        overrides["ECHOBRIDGE_MEMKERNEL_STORE_PATH"] = args.memkernel_store
        overrides["ECHOBRIDGE_MEMKERNEL_AUDIT_PATH"] = args.memkernel_store + ".audit.jsonl"
        overrides["ECHOBRIDGE_MEMKERNEL_SAVE_INTERVAL_S"] = str(args.memkernel_save_interval_s)
        for p in (args.memkernel_store, args.memkernel_store + ".epoch", args.memkernel_store + ".tmp"):
            try:
                os.remove(p)
            except OSError:
                pass
    gw = Gateway(fake_llm, overrides=overrides)

    samples: list[dict[str, Any]] = []
    stop_sampler = threading.Event()
    t0 = time.monotonic()

    def sampler_loop() -> None:
        while not stop_sampler.is_set():
            now = time.monotonic() - t0
            rec: dict[str, Any] = {"t_s": round(now, 1)}
            smi = query_nvidia_smi()
            if smi:
                rec.update(smi)
            try:
                hz = gw.get("/healthz", timeout=3).json()
                rec["rss_mb"] = hz.get("rss_mb")
                rec["active"] = hz.get("active") is not None
                rec["uptime_s"] = hz.get("uptime_s")
            except Exception as exc:
                rec["healthz_err"] = repr(exc)
            samples.append(rec)
            stop_sampler.wait(args.sample_s)

    gw.start(timeout=180.0, wait="readyz")
    t0 = time.monotonic()
    metrics_start = parse_metrics(gw.get("/metrics", timeout=5).text)
    readyz_start = gw.get("/readyz", timeout=5).json()
    sampler_thread = threading.Thread(target=sampler_loop, name="soak-sampler", daemon=True)
    sampler_thread.start()

    turn_stats: dict[str, Any] = {
        "counts": Counter(),
        "asr_to_audio_ms": [],
        "asr_to_audio_normal_ms": [],
        "asr_to_audio_slow_preempt_ms": [],
        "cancel_ms": [],
        "turn_total_ms": [],
        "errors": [],
        "reconnects": 0,
    }

    ws: Ws | None = None
    turn_idx = 0
    deadline = t0 + args.duration_s
    last_progress = t0

    try:
        while time.monotonic() < deadline:
            if gw.proc is None or gw.proc.poll() is not None:
                turn_stats["errors"].append(
                    f"gateway exited unexpectedly with rc={gw.proc.returncode if gw.proc else None}"
                )
                break

            if ws is None or (turn_idx > 0 and turn_idx % args.reconnect_every == 0):
                if ws is not None:
                    await ws.close()
                    ws = None
                    turn_stats["reconnects"] += 1
                    for _ in range(40):
                        if gw.get("/healthz", timeout=3).json().get("active") is None:
                            break
                        await asyncio.sleep(0.05)
                ws = await Ws.connect(gw)
                await ws.session_create(tools=TOOLS)

            mode_slot = turn_idx % 8
            clip = clips[turn_idx % len(clips)]
            turn_t0 = time.monotonic()

            if mode_slot in (0, 2, 4, 6):
                mode = "normal"
                text = NORMAL_REPLIES[turn_idx % len(NORMAL_REPLIES)]
                fake_llm.reset(wrap_reply(Reply(text=text, first_delay_s=0.08, chunk_delay_s=0.02)))
            elif mode_slot == 1:
                mode = "slow_preempt"
                text = PREEMPT_SLOW_REPLIES[turn_idx % len(PREEMPT_SLOW_REPLIES)]
                fake_llm.reset(wrap_reply(Reply(text=text, first_delay_s=1.0, chunk_delay_s=0.02)))
            elif mode_slot == 3:
                mode = "cancel"
                text = "这是一段比较长的回复，用来测试在语音播放刚开始时被用户打断取消的延迟和状态清理是否完全正常。"
                fake_llm.reset(wrap_reply(Reply(text=text, first_delay_s=0.05, chunk_delay_s=0.02)))
            elif mode_slot == 5:
                mode = "tool"
                tname = "set_emotion" if (turn_idx // 8) % 2 == 0 else "get_time"
                targs = {"emotion": "happy"} if tname == "set_emotion" else {}
                followup = TOOL_FOLLOWUP_REPLIES[(turn_idx // 8) % len(TOOL_FOLLOWUP_REPLIES)]
                hop0 = Reply(
                    text="",
                    tool_calls=[ToolCallSpec(name=tname, arguments=targs)],
                    first_delay_s=0.08,
                    chunk_delay_s=0.02,
                )
                hop1 = Reply(text=followup, first_delay_s=0.06, chunk_delay_s=0.02)

                def _tool_route(req: RecordedRequest, h0: Reply = hop0, h1: Reply = hop1) -> Reply:
                    return h0 if hop_of(req) == 0 else h1

                fake_llm.reset(wrap_reply(_tool_route))
            else:
                mode = "cancel_slow"
                text = "好的我来帮你查一下详细的资料，这部分内容有点多，需要花几秒钟一步步说明。"
                fake_llm.reset(wrap_reply(Reply(text=text, first_delay_s=0.8, chunk_delay_s=0.02)))

            try:
                mark = ws.index()
                await ws.append_pcm(clip, realtime=True, frame_ms=20)
                await ws.append_pcm(tail_sil, realtime=True, frame_ms=20)

                asr_ev = await ws.wait_for((ASR_DONE, ASR_FAIL, "error"), after=mark, timeout=25)
                if asr_ev.type != ASR_DONE:
                    turn_stats["errors"].append(f"turn {turn_idx} ({mode}): unexpected {asr_ev.type}: {asr_ev.data}")
                    turn_idx += 1
                    continue

                if mode in ("cancel", "cancel_slow"):
                    first_aud = await ws.wait_for("response.output_audio.delta", after=mark, timeout=25)
                    dt_ms = (first_aud.t - asr_ev.t) * 1000.0
                    turn_stats["asr_to_audio_ms"].append(dt_ms)
                    t_cancel = await ws.send({"type": "response.cancel"})
                    term = await ws.wait_for(("response.canceled", "response.done"), after=mark, timeout=20)
                    if term.type == "response.canceled":
                        turn_stats["cancel_ms"].append((term.t - t_cancel) * 1000.0)
                    else:
                        turn_stats["errors"].append(f"turn {turn_idx} ({mode}): finished before cancel")
                elif mode == "tool":
                    fc_ev = await ws.wait_for((FC_DONE, "response.done", "error"), after=mark, timeout=25)
                    if fc_ev.type == FC_DONE:
                        hop0_rid = fc_ev.data.get("response_id", "")
                        fc_items = fc_ev.data.get("items") or []
                        tool_results = [
                            {
                                "type": "message",
                                "role": "tool",
                                "call_id": it.get("call_id", ""),
                                "content": [{"type": "input_text", "text": json.dumps({"ok": True, "time": "20:00"})}],
                            }
                            for it in fc_items
                            if it.get("call_id")
                        ]
                        after_tool = ws.index()
                        await ws.send(
                            {
                                "type": "conversation.item.create",
                                "event_id": f"soak_tool_{turn_idx}",
                                "items": tool_results,
                            }
                        )
                        term = await ws.wait_for(
                            ("response.done", "response.canceled"),
                            after=after_tool,
                            where=lambda d, r0=hop0_rid: d.get("response_id", "") != r0,
                            timeout=35,
                        )
                        if term.type != "response.done":
                            turn_stats["errors"].append(f"turn {turn_idx} (tool): terminal={term.type}")
                    else:
                        turn_stats["errors"].append(f"turn {turn_idx} (tool): expected {FC_DONE}, got {fc_ev.type}")
                else:
                    first_aud = await ws.wait_for("response.output_audio.delta", after=mark, timeout=25)
                    dt_ms = (first_aud.t - asr_ev.t) * 1000.0
                    turn_stats["asr_to_audio_ms"].append(dt_ms)
                    if mode == "normal":
                        turn_stats["asr_to_audio_normal_ms"].append(dt_ms)
                    elif mode == "slow_preempt":
                        turn_stats["asr_to_audio_slow_preempt_ms"].append(dt_ms)
                    term = await ws.wait_done(after=mark, timeout=45)
                    if term.type != "response.done":
                        turn_stats["errors"].append(f"turn {turn_idx} ({mode}): terminal={term.type}")

                # Check no error events occurred during this turn
                for ev in ws.events[mark:]:
                    if ev.type == "error":
                        turn_stats["errors"].append(f"turn {turn_idx} ({mode}): ws error: {ev.data}")

                turn_stats["counts"][mode] += 1
                turn_stats["counts"]["total"] += 1
                turn_stats["turn_total_ms"].append((time.monotonic() - turn_t0) * 1000.0)
            except Exception as exc:
                turn_stats["errors"].append(f"turn {turn_idx} ({mode}) exception: {exc!r}")
                if ws is not None:
                    try:
                        await ws.close()
                    except Exception:
                        pass
                    ws = None

            turn_idx += 1
            if time.monotonic() - last_progress >= 60.0:
                last_progress = time.monotonic()
                elapsed = int(last_progress - t0)
                latest = samples[-1] if samples else {}
                print(
                    f"[soak {elapsed:4d}s/{args.duration_s}s] turns={turn_stats['counts']['total']} "
                    f"errs={len(turn_stats['errors'])} "
                    f"vram={latest.get('vram_used_mib')}MiB rss={latest.get('rss_mb')}MB "
                    f"asr2aud_p50={percentile(turn_stats['asr_to_audio_ms'], 50)}ms "
                    f"cancel_p50={percentile(turn_stats['cancel_ms'], 50)}ms",
                    flush=True,
                )

            await asyncio.sleep(0.15)
    finally:
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass
        stop_sampler.set()
        sampler_thread.join(timeout=5)
        try:
            metrics_end = parse_metrics(gw.get("/metrics", timeout=5).text)
        except Exception:
            metrics_end = {}
        log_path = gw.log_path
        stop_rc = gw.stop()
        fake_llm.stop()

    elapsed_total = round(time.monotonic() - t0, 2)

    log_errors: list[str] = []
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if re.search(r"\bERROR\b", line):
                log_errors.append(line)

    warmup_cut = min(60.0, args.duration_s * 0.15)
    post_warmup = [s for s in samples if s["t_s"] >= warmup_cut]
    if len(post_warmup) < 2:
        post_warmup = samples

    vrams = [s["vram_used_mib"] for s in post_warmup if isinstance(s.get("vram_used_mib"), int)]
    all_vrams = [s["vram_used_mib"] for s in samples if isinstance(s.get("vram_used_mib"), int)]
    all_free = [s["vram_free_mib"] for s in samples if isinstance(s.get("vram_free_mib"), int)]
    rss_vals = [s["rss_mb"] for s in post_warmup if isinstance(s.get("rss_mb"), (int, float))]

    vram_start = vrams[0] if vrams else None
    vram_end = vrams[-1] if vrams else None
    vram_max = max(all_vrams) if all_vrams else None
    vram_min = min(all_vrams) if all_vrams else None
    vram_free_min = min(all_free) if all_free else None
    vram_drift = (vram_end - vram_start) if (vram_start is not None and vram_end is not None) else None
    vram_span = (max(vrams) - min(vrams)) if vrams else None

    rss_start = round(rss_vals[0], 2) if rss_vals else None
    rss_end = round(rss_vals[-1], 2) if rss_vals else None
    rss_max = round(max(rss_vals), 2) if rss_vals else None
    rss_drift = round(rss_end - rss_start, 2) if (rss_start is not None and rss_end is not None) else None

    metrics_delta = {
        k: round(metrics_end.get(k, 0.0) - metrics_start.get(k, 0.0), 3)
        for k in sorted(set(metrics_start) | set(metrics_end))
        if metrics_end.get(k, 0.0) != metrics_start.get(k, 0.0)
    }

    mk_invariants: dict[str, Any] | None = None
    if args.memkernel_store:
        dll = args.memkernel_dll or str(Path(args.cmd).resolve().parent / ("memkernel.dll" if os.name == "nt" else "libmemkernel.so"))
        inv_ok, inv_p, inv_msg = verify_memkernel_invariants(dll, args.memkernel_store)
        mk_invariants = {
            "ok": inv_ok,
            "pressure": inv_p,
            "message": inv_msg,
            "write_llm_calls": mk_write_calls[0],
            "recall_total": metrics_end.get("echobridge_memkernel_recall_total", 0.0),
            "recall_cache_hit_ratio": metrics_end.get("echobridge_memkernel_recall_cache_hit_ratio", 0.0),
            "recall_errors": metrics_end.get("echobridge_memkernel_recall_errors_total", 0.0),
            "write_llm_errors": metrics_end.get("echobridge_memkernel_write_llm_errors_total", 0.0),
        }

    gates = {
        "zero_turn_errors": len(turn_stats["errors"]) == 0,
        "zero_log_errors": len(log_errors) == 0,
        "vram_headroom_ge_1024": vram_free_min is not None and vram_free_min >= 1024,
        "vram_drift_le_50": vram_drift is not None and abs(vram_drift) <= 50,
        "rss_drift_le_50": rss_drift is not None and abs(rss_drift) <= 50,
    }
    if mk_invariants is not None:
        gates["memkernel_invariants_ok"] = bool(mk_invariants["ok"])
        gates["memkernel_zero_errors"] = (
            mk_invariants["recall_errors"] == 0.0 and mk_invariants["write_llm_errors"] == 0.0
        )
    gates["all_passed"] = all(gates.values())

    report = {
        "duration_target_s": args.duration_s,
        "duration_actual_s": elapsed_total,
        "cmd": args.cmd,
        "preempt": bool(args.preempt),
        "stop_rc": stop_rc,
        "log_path": str(log_path),
        "readyz_start": readyz_start,
        "counts": dict(turn_stats["counts"]),
        "reconnects": turn_stats["reconnects"],
        "latency_ms": {
            "asr_to_audio_all": summarize(turn_stats["asr_to_audio_ms"]),
            "asr_to_audio_normal": summarize(turn_stats["asr_to_audio_normal_ms"]),
            "asr_to_audio_slow_preempt": summarize(turn_stats["asr_to_audio_slow_preempt_ms"]),
            "cancel": summarize(turn_stats["cancel_ms"]),
            "turn_total": summarize(turn_stats["turn_total_ms"]),
        },
        "vram_mib": {
            "warmup_cut_s": warmup_cut,
            "start_post_warmup": vram_start,
            "end": vram_end,
            "min_all": vram_min,
            "max_all": vram_max,
            "free_min_all": vram_free_min,
            "drift_end_minus_start": vram_drift,
            "span_post_warmup": vram_span,
        },
        "memkernel": mk_invariants,
        "rss_mb": {
            "start_post_warmup": rss_start,
            "end": rss_end,
            "max_post_warmup": rss_max,
            "drift_end_minus_start": rss_drift,
        },
        "turn_errors_count": len(turn_stats["errors"]),
        "turn_errors": turn_stats["errors"][:50],
        "log_errors_count": len(log_errors),
        "log_errors": log_errors[:50],
        "metrics_delta": metrics_delta,
        "gates": gates,
        "samples_count": len(samples),
        "samples": samples,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="EchoBridge Phase 5 1-hour E2E soak test")
    ap.add_argument("--cmd", required=True, help="Gateway server command")
    ap.add_argument("--env-file", default="", help="Path to echobridge.env")
    ap.add_argument("--duration-s", type=int, default=3600, help="Soak duration in seconds (default 3600)")
    ap.add_argument("--sample-s", type=float, default=10.0, help="VRAM/RSS polling interval in seconds")
    ap.add_argument("--reconnect-every", type=int, default=20, help="Reconnect WebSocket every N turns")
    ap.add_argument("--preempt", type=int, default=1, help="Enable preempt engine (1 or 0)")
    ap.add_argument("--memkernel-embed", default="", help="MemKernel embedding GGUF path")
    ap.add_argument("--memkernel-rerank", default="", help="MemKernel reranker GGUF path")
    ap.add_argument("--memkernel-store", default="", help="MemKernel .npz store path for soak")
    ap.add_argument("--memkernel-save-interval-s", type=int, default=120, help="Periodic crash-safe save interval (s)")
    ap.add_argument("--memkernel-dll", default="", help="Path to memkernel.dll / libmemkernel.so for invariant check")
    ap.add_argument("--out", default="var/bench/phase9/p5_verify/soak_1h.json", help="Output JSON report path")
    args = ap.parse_args()

    report = asyncio.run(run_soak(args))
    summary = {k: v for k, v in report.items() if k not in ("samples", "readyz_start", "metrics_delta")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["gates"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
