#!/usr/bin/env python3
"""PHASE9 phase 3, llm module: checks of the C++ LLM client (interfaces §6.4, §8.2; plan §4.8.2-5).

Drives ``echobridge-gateway-tool --llm-check ...`` against
  * the black-box FakeLLM (tests/blackbox/harness.py, reused as is) for every network behaviour,
  * the Python payload builder (llm_deepseek.py DeepSeekLLM.stream, captured before the request) for
    the body bytes, and
  * the Python SSE parser (DeepSeekLLM._parse_sse fed through httpx's own TextDecoder + LineDecoder)
    for the event lists, at every split size.

CPU only, no real network except the optional TLS smoke (--tls), which sends ONE GET to the provider's
/models without any credential and reports only the HTTP status.

Run (from the repo root, in ~/.venvs/echobridge):
  LD_LIBRARY_PATH=$HOME/build/fork-snap/bin python scripts/llm_client_check.py \
      --tool ~/work/p3/llm/build/echobridge-gateway-tool [--only GROUP ...] [--tls]
Writes var/bench/phase9/p3_llm/llm_client_check.{json,log}.  Exit 0 iff every check passed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import httpx  # noqa: E402
from httpx._decoders import LineDecoder, TextDecoder  # noqa: E402

from echobridge.config import Settings  # noqa: E402
from echobridge.llm_deepseek import DeepSeekLLM  # noqa: E402
from echobridge.prompts import build_system_prompt  # noqa: E402
from echobridge.tools import convert_tools  # noqa: E402
from tests.blackbox.harness import FakeLLM, Reply, ToolCallSpec, free_port  # noqa: E402

OUT_DIR = ROOT / "var/bench/phase9/p3_llm"
RUNS_DIR = OUT_DIR / "runs"  # raw stdout/stderr per network scenario (--runs-dir)
KEY_ENV = "LLMCHK_FAKE_KEY"
FAKE_KEY = "bb-llm-key-check"  # a fake key: the FakeLLM records it, the tool never prints it
FT = 1.5     # test_llm_upstream.py FIRST_TOKEN_S
TOTAL = 4.0  # test_llm_upstream.py TOTAL_S

RESULTS: list[dict[str, Any]] = []
LOG: list[str] = []


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.append(msg)


def record(group: str, name: str, ok: bool, **details: Any) -> bool:
    RESULTS.append({"group": group, "name": name, "ok": bool(ok), **details})
    log(f"{'ok  ' if ok else 'FAIL'} {group}/{name} " + json.dumps(details, ensure_ascii=False, default=str))
    return ok


# ---------------------------------------------------------------------------
# tool runner
# ---------------------------------------------------------------------------


class Run:
    def __init__(self, rc: int, lines: list[tuple[float, Any]], stderr: str, t0: float, t1: float, raw: bytes):
        self.rc, self.lines, self.stderr, self.t0, self.t1, self.raw = rc, lines, stderr, t0, t1, raw

    def items(self, stream: str | None = None) -> list[tuple[float, dict]]:
        return [(t, j) for t, j in self.lines if isinstance(j, dict) and "type" in j
                and (stream is None or j.get("stream") == stream)]

    def text(self, stream: str = "chat1") -> str:
        return "".join(j.get("text", "") for _, j in self.items(stream) if j["type"] == "text")

    def terminal(self, stream: str = "chat1") -> tuple[float, dict] | tuple[None, None]:
        for t, j in self.items(stream):
            if j["type"] in ("end", "tool_calls", "failed"):
                return t, j
        return None, None

    def stats(self, stream: str = "chat1") -> dict:
        for _, j in self.lines:
            if isinstance(j, dict) and j.get("stream") == stream and "stats" in j:
                return j["stats"]
        return {}


def run_tool(tool: str, args: list[str], timeout: float = 150.0, scenario: str = "") -> Run:
    env = dict(os.environ)
    env[KEY_ENV] = FAKE_KEY
    t0 = time.monotonic()
    p = subprocess.Popen([tool, "--llm-check", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    lines: list[tuple[float, Any]] = []
    raw_parts: list[bytes] = []

    def reader() -> None:
        assert p.stdout is not None
        for raw in p.stdout:
            raw_parts.append(raw)
            stamp = time.monotonic()
            s = raw.strip()
            if s.startswith(b"{"):
                try:
                    lines.append((stamp, json.loads(s)))
                except ValueError:
                    lines.append((stamp, s.decode("utf-8", "replace")))
            elif s:
                lines.append((stamp, s.decode("utf-8", "replace")))

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    assert p.stderr is not None
    err = p.stderr.read().decode("utf-8", "replace")
    try:
        rc = p.wait(timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = -9
    th.join(5)
    t1 = time.monotonic()
    if scenario:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        (RUNS_DIR / f"{scenario}.stdout").write_bytes(b"".join(raw_parts))
        (RUNS_DIR / f"{scenario}.stderr").write_text(f"$ {' '.join(['--llm-check', *args])}\n" + err)
    return Run(rc, lines, err, t0, t1, b"".join(raw_parts))


def fake_args(fake: FakeLLM, mode: str, *extra: str, path: str = "/v1/chat/completions", key: bool = True) -> list[str]:
    # the tool takes the mode as its first word, then flags
    a = [mode, "--origin", f"http://{fake.host}:{fake.port}", "--path", path]
    if key:
        a += ["--key-env", KEY_ENV]
    return a + list(extra)


def faults(*extra: str) -> list[str]:
    return ["--ft", str(FT), "--total", str(TOTAL), "--prewarm", "0", *extra]


class Fake:
    """One FakeLLM per scenario, so requests and connections start empty."""

    def __enter__(self) -> FakeLLM:
        self.f = FakeLLM().start()
        return self.f

    def __exit__(self, *exc: Any) -> None:
        self.f.stop()


def conn_by_id(fake: FakeLLM, conn_id: int):
    for c in fake.connections():
        if c.conn_id == conn_id:
            return c
    return None


def wait_ended(fake: FakeLLM, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all(r.ended_at is not None for r in fake.chat_requests()):
            return
        time.sleep(0.02)


# ---------------------------------------------------------------------------
# unit
# ---------------------------------------------------------------------------


def group_unit(tool: str) -> None:
    r = run_tool(tool, ["unit"], scenario="unit")
    summary = [j for _, j in r.lines if isinstance(j, dict) and j.get("unit") == "sse"]
    fails = [s for _, s in r.lines if isinstance(s, str) and s.startswith("FAIL")]
    record("unit", "sse_parser_cases", r.rc == 0 and bool(summary) and summary[0]["mismatches"] == 0,
           cases=summary[0]["cases"] if summary else None, mismatches=summary[0]["mismatches"] if summary else None,
           fails=fails[:5])


# ---------------------------------------------------------------------------
# body: identical bytes to llm_deepseek.py's payload as httpx sends it
# ---------------------------------------------------------------------------


class _Captured(Exception):
    pass


def python_payload(settings: Settings, messages: list, tools: list) -> tuple[bytes, dict, dict]:
    captured: dict[str, Any] = {}

    class FakeClient:
        def stream(self, method, url, json=None, headers=None):  # noqa: A002
            captured.update(method=method, url=url, json=json, headers=headers)
            raise _Captured()

        async def aclose(self):
            return None

    async def go() -> None:
        llm = DeepSeekLLM(settings)
        await llm._client.aclose()
        llm._client = FakeClient()  # type: ignore[assignment]
        try:
            async for _ in llm.stream(messages, tools):
                pass
        except _Captured:
            pass

    asyncio.run(go())
    payload = captured["json"]
    wire = httpx.Request("POST", captured["url"], json=payload).content  # httpx 0.28's exact encoding
    return wire, payload, captured["headers"]


def body_corpus() -> list[tuple[str, list, list]]:
    sys_prompt = build_system_prompt("")
    persona = build_system_prompt("你是小鲸鱼，一个温柔的助手。\n说话要简短。\t\"引号\" \\ 反斜杠")
    volc = [
        {"type": "function", "name": "set_emotion", "description": "改变表情",
         "parameters": {"type": "object", "properties": {"emotion": {"type": "string", "enum": ["happy", "sad"]}},
                        "required": ["emotion"]}},
        {"type": "function", "name": "get_weather", "description": "查询天气",
         "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}},
    ]
    tools = convert_tools(volc)
    m1 = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "你好呀，今天过得怎么样？"}]
    m2 = [
        {"role": "system", "content": persona},
        {"role": "user", "content": "北京天气如何？😀 control:\x01\x1f del:\x7f ls:\u2028 ps:\u2029 nel:\x85"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_bb_0", "type": "function",
             "function": {"name": "get_weather", "arguments": "{\"city\": \"北京\"}"}}]},
        {"role": "tool", "tool_call_id": "call_bb_0", "content": "晴，25°C"},
        {"role": "assistant", "content": "北京今天晴。"},
        {"role": "user", "content": "x" * 3000 + "\n\r\t\b\f/<>&'"},
    ]
    return [("m1_no_tools", m1, []), ("m1_tools", m1, tools), ("m2_history_tools", m2, tools),
            ("m2_no_tools", m2, [])]


def group_body(tool: str) -> None:
    settings_variants = [
        ("default", dict(llm_model="deepseek-v4.1-flash", llm_max_tokens=400, llm_temperature=0.6,
                         llm_thinking="disabled")),
        ("custom_enabled", dict(llm_model="bb-custom-model", llm_max_tokens=123, llm_temperature=0.25,
                                llm_thinking="enabled")),
        ("t1_0", dict(llm_model="m", llm_max_tokens=1, llm_temperature=1.0, llm_thinking="disabled")),
        ("t0_enabled", dict(llm_model="deepseek-v4.1-flash", llm_max_tokens=2048, llm_temperature=0.0,
                            llm_thinking="enabled")),
        ("t1_3", dict(llm_model="模型", llm_max_tokens=400, llm_temperature=1.3, llm_thinking="disabled")),
    ]
    work = OUT_DIR / "body"
    work.mkdir(parents=True, exist_ok=True)
    n = bad = 0
    first_fail: dict[str, Any] | None = None
    headers_checked = None
    for mname, messages, tools in body_corpus():
        (work / f"{mname}.messages.json").write_text(json.dumps(messages, ensure_ascii=False))
        (work / f"{mname}.tools.json").write_text(json.dumps(tools, ensure_ascii=False))
        for sname, kw in settings_variants:
            for choice in (["auto", "none"] if tools else ["auto"]):
                st = Settings(llm_api_key=FAKE_KEY, **kw)
                want, payload, headers = python_payload(st, messages, tools)
                if choice == "none":
                    # FIX #6 (plan §4.8.6): hop 3 sends tool_choice "none"; Python always sent "auto", so the
                    # reference is Python's payload with that one value replaced (key order kept)
                    payload["tool_choice"] = "none"
                    want = httpx.Request("POST", "http://x/", json=payload).content
                headers_checked = headers
                args = ["body", "--messages", str(work / f"{mname}.messages.json"),
                        "--tools", str(work / f"{mname}.tools.json"), "--tool-choice", choice,
                        "--model", kw["llm_model"], "--thinking", kw["llm_thinking"],
                        "--max-tokens", str(kw["llm_max_tokens"]), "--temperature", repr(kw["llm_temperature"])]
                r = run_tool(tool, args)
                n += 1
                if r.rc != 0 or r.raw != want:
                    bad += 1
                    if first_fail is None:
                        k = next((i for i in range(min(len(r.raw), len(want))) if r.raw[i] != want[i]),
                                 min(len(r.raw), len(want)))
                        first_fail = {"case": f"{mname}/{sname}/{choice}", "rc": r.rc, "at": k,
                                      "cpp": r.raw[max(0, k - 40):k + 40].decode("utf-8", "replace"),
                                      "py": want[max(0, k - 40):k + 40].decode("utf-8", "replace")}
    record("body", "bytes_identical_to_python_payload", bad == 0, cases=n, mismatches=bad, first_fail=first_fail)
    # Header names only. The default Go URL requires a stable session ID.
    record("body", "python_header_names", headers_checked is not None
           and sorted(headers_checked) == ["Accept", "Authorization", "Content-Type", "User-Agent", "x-opencode-session"],
           names=sorted(headers_checked or {}))


# ---------------------------------------------------------------------------
# sse: identical event lists to the Python parser for every split
# ---------------------------------------------------------------------------


def sse(delta: dict | None = None, finish: str | None = None) -> str:
    chunk = {"id": "chatcmpl-raw", "object": "chat.completion.chunk", "created": 1, "model": "bb-model",
             "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
    return "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"


def sse_obj(obj: Any) -> str:
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


def frag(index: Any, call_id: Any = None, name: Any = None, arguments: Any = None, drop_index: bool = False) -> str:
    call: dict[str, Any] = {} if drop_index else {"index": index}
    if call_id is not None:
        call["id"] = call_id
        call["type"] = "function"
    fn: dict[str, Any] = {}
    if name is not None:
        fn["name"] = name
    if arguments is not None:
        fn["arguments"] = arguments
    call["function"] = fn
    return sse({"tool_calls": [call]})


DONE = "data: [DONE]\n\n"


def sse_corpus() -> dict[str, bytes]:
    b = lambda s: s.encode("utf-8")  # noqa: E731
    basic = [sse({"role": "assistant", "content": ""}), sse({"content": "今天"}), sse({"content": "过得"}),
             sse({"content": "很好，谢谢你。"}), sse({}, "stop"), DONE]
    c: dict[str, bytes] = {}
    c["c01_basic_lf"] = b("".join(basic))
    c["c02_crlf"] = b("".join(basic).replace("\n", "\r\n"))
    c["c03_cr"] = b("".join(basic).replace("\n", "\r"))
    c["c04_comments_events_usage"] = b("".join([
        ": keep-alive\n\n", sse({"role": "assistant", "content": None, "reasoning_content": ""}),
        sse({"content": None, "reasoning_content": "用户在问候我"}), ": still thinking\n\n",
        sse({"content": "今天"}), "event: message\n" + sse({"content": "很好"}), "id: 9\nretry: 10\n\n",
        sse({}, "stop"),
        sse_obj({"id": "x", "object": "chat.completion.chunk", "choices": [],
                 "usage": {"prompt_tokens": 20, "completion_tokens": 9}}), DONE]))
    c["c05_bad_json"] = b("".join([sse({"content": "一"}), "data: {not json\n\n", "data: \n\n", "data:\n\n",
                                   "data: {\"choices\": [\n\n", sse({"content": "二"}), DONE]))
    c["c06_error_after_content"] = b("".join([sse({"content": "我先说"}),
                                              sse_obj({"error": {"message": "upstream exploded", "type": "server_error"}}),
                                              sse({"content": "不该出现"}), DONE]))
    c["c07_error_before_content"] = b("".join([sse({"role": "assistant"}), sse_obj({"error": "rate limited"}), DONE]))
    c["c08_tool_fragments"] = b("".join([
        sse({"role": "assistant", "content": None}),
        frag(0, "call_bb_emotion", "set_emotion", ""), frag(1, "call_bb_weather", "get_weather", ""),
        frag(0, arguments='{"emo'), frag("1", arguments='{"city":'), frag(0, arguments='tion": "happy"}'),
        frag(1.7, arguments=' "北京"}'), frag(None, drop_index=True, arguments=""), frag(4, call_id=77, name="n77"),
        frag(6, call_id="nameless", arguments="{}"), frag(3, name="no_args"), sse({}, "tool_calls"), DONE]))
    c["c09_done_then_more"] = b("".join([sse({"content": "完"}), DONE, sse({"content": "多余"}), DONE]))
    c["c10_no_done_clean_end"] = b("".join([sse({"role": "assistant", "content": ""}), sse({"content": "没有结束"}),
                                            sse({"content": "标记也行。"}), sse({}, "stop")]))
    c["c11_unterminated_last"] = b("".join([sse({"content": "甲"})]) + sse({"content": "乙"}).rstrip("\n"))
    c["c12_data_spacing"] = b('data:{"choices":[{"delta":{"content":"紧"}}]}\n\ndata:   [DONE]  \n\n')
    c["c13_malformed_not_object"] = b("".join([sse({"content": "前"}), "data: [1,2]\n\n", sse({"content": "后"})]))
    c["c14_malformed_number_event"] = b("".join([sse({"content": "前"}), "data: 42\n\n"]))
    c["c15_malformed_choice_delta"] = b("".join([sse_obj({"choices": [{"delta": None}]}), sse({"content": "可"}),
                                                 sse_obj({"choices": [{"delta": "x"}]}), sse({"content": "否"})]))
    c["c16_tool_calls_types"] = b("".join([sse({"tool_calls": "abc"}), sse({"tool_calls": {"index": 0}}),
                                           sse({"tool_calls": [1, "x", None]}), sse({"content": "好"}),
                                           sse({"content": "坏", "tool_calls": 5})]))
    c["c17_utf8_multibyte"] = b("".join([sse({"content": "你好😀" * 20}), sse({"content": "é̂ 🇨🇳 𝄞"}), DONE]))
    c["c18_invalid_utf8"] = (b(sse({"content": "A"})) +
                             b'data: {"choices":[{"delta":{"content":"a\xffb\xe4\xbdc\xf0\x9f"}}]}\n\n' +
                             b'data: {"choices":[{"delta":{"content":"\xed\xa0\x80z"}}]}\n\n' + b(DONE))
    c["c19_trailing_cr_eof"] = b(sse({"content": "回车"}).rstrip("\n") + "\r")
    c["c20_mixed_newlines"] = b(sse({"content": "a"}).replace("\n\n", "\r\n") + sse({"content": "b"}).replace("\n\n", "\r") +
                                sse({"content": "c"}).replace("\n\n", "\n") + "data: [DONE]\r\n")
    c["c21_content_types"] = b("".join([sse({"content": 5}), sse({"content": ["x"]}), sse({"content": None}),
                                        sse({"content": ""}), sse({"content": "  有空格  "}), DONE]))
    c["c22_unicode_space_strip"] = b('data:\u3000{"choices":[{"delta":{"content":" A "}}]}\u3000\u00a0\n\n' + DONE)
    c["c23_error_falsy"] = b("".join([sse_obj({"error": None, "choices": [{"delta": {"content": "1"}}]}),
                                      sse_obj({"error": "", "choices": []}), sse_obj({"error": 0}),
                                      sse_obj({"error": False}), sse_obj({"error": []}), sse_obj({"error": {}}),
                                      sse({"content": "2"}), sse_obj({"error": "boom"}), sse({"content": "3"})]))
    c["c24_large_event"] = b("".join([sse({"content": "长" * 5000}), sse({"content": "x" * 20000}), DONE]))
    c["c25_index_types"] = b("".join([frag(True, "t", "f_true"), frag(False, "f", "f_false"), frag("  2 ", "s", "f_str"),
                                      frag("1_0", "u", "f_under"), sse({}, "tool_calls")]))
    c["c26_bad_index_raises"] = b("".join([frag(0, "a", "f0"), frag("one", "b", "f1"), DONE]))
    c["c27_function_not_object"] = b("".join([frag(0, "a", "f0"), sse({"tool_calls": [{"index": 1, "function": "f"}]}), DONE]))
    # known divergences (reported, not failures)
    c["dev_splitlines_u2028"] = b("".join([sse({"content": "行\u2028分隔"}), sse({"content": "下\x85一"}), DONE]))
    c["chg_nonstring_args"] = b("".join([frag(0, "c", "obj", {"a": 1, "b": [True, None]}), frag(0, arguments={"c": "d"}),
                                         DONE]))
    return c


async def _py_parse(chunks: list[bytes]) -> dict[str, Any]:
    settings = Settings(llm_api_key=FAKE_KEY, llm_first_token_timeout_s=1000.0, llm_total_timeout_s=1000.0)
    llm = DeepSeekLLM(settings)
    state = {"exhausted": False}

    class FakeResponse:
        def aiter_lines(self):
            async def gen():
                # httpx Response.aiter_lines: TextDecoder(errors="replace") then LineDecoder (_models.py:1007-1035)
                dec, lines = TextDecoder("utf-8"), LineDecoder()
                for chunk in chunks:
                    text = dec.decode(chunk)
                    if text:
                        for line in lines.decode(text):
                            yield line
                text = dec.flush()
                if text:
                    for line in lines.decode(text):
                        yield line
                for line in lines.flush():
                    yield line
                state["exhausted"] = True
            return gen()

    texts: list[str] = []
    calls: list[list[str]] | None = None
    error = None
    try:
        async for d in llm._parse_sse(FakeResponse(), time.perf_counter()):  # type: ignore[arg-type]
            if d.text:
                texts.append(d.text)
            if d.done:
                calls = [[c.call_id, c.name, c.arguments] for c in d.tool_calls]
    except Exception as exc:  # Python raises where the C++ parser reports Error
        error = f"{type(exc).__name__}: {exc}"
    await llm.close()
    return {"texts": texts, "calls": calls, "error": error,
            "done": error is None and not state["exhausted"]}


def py_parse(body: bytes, split: int) -> dict[str, Any]:
    if split == 0:
        chunks = [body]
    else:
        chunks = [body[i:i + split] for i in range(0, len(body), split)]
    return asyncio.run(_py_parse(chunks))


def group_sse(tool: str) -> None:
    corpus_dir = OUT_DIR / "sse_corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    total = bad = 0
    fails: list[dict] = []
    divergences: dict[str, Any] = {}
    for name, body in sse_corpus().items():
        path = corpus_dir / f"{name}.sse"
        path.write_bytes(body)
        r = run_tool(tool, ["sse", "--in", str(path)])
        if r.rc != 0:
            bad += 1
            fails.append({"file": name, "rc": r.rc})
            continue
        by_split: dict[int, dict] = {}
        for _, j in r.lines:
            if not isinstance(j, dict):
                continue
            s = by_split.setdefault(j["split"], {"texts": [], "final": None})
            if "type" in j:
                if j["type"] == "text":
                    s["texts"].append(j["text"])
            else:
                s["final"] = j
        file_bad = 0
        for split, s in sorted(by_split.items()):
            py = py_parse(body, split)
            fin = s["final"]
            cpp = {"texts": s["texts"], "error": fin["error"], "done": fin["done"],
                   "calls": None if fin["error"] else [[c["id"], c["name"], c["arguments"]] for c in fin["tool_calls"]]}
            same = (cpp["texts"] == py["texts"] and cpp["error"] == (py["error"] is not None)
                    and cpp["done"] == py["done"] and (cpp["error"] or cpp["calls"] == py["calls"]))
            if name.startswith(("dev_", "chg_")):
                if not same and name not in divergences:
                    divergences[name] = {"split": split, "cpp": cpp, "py": py}
                continue
            total += 1
            if not same:
                bad += 1
                file_bad += 1
                if len(fails) < 8:
                    fails.append({"file": name, "split": split, "cpp": cpp, "py": py})
        if name.startswith(("dev_", "chg_")) and name not in divergences:
            divergences[name] = "no divergence observed"
    record("sse", "event_lists_identical_to_python_parser", bad == 0, files=len(sse_corpus()) - 2,
           comparisons=total, mismatches=bad, fails=fails)
    record("sse", "known_divergences_reported", True, divergences=divergences)


# ---------------------------------------------------------------------------
# shapes: what test_llm_upstream.py:214-249 and 543-565 check, at the FakeLLM
# ---------------------------------------------------------------------------


def group_shapes(tool: str) -> None:
    with Fake() as fake:
        fake.default_reply = Reply(text="今天天气很好。")
        r = run_tool(tool, fake_args(fake, "chat", "--prewarm", "0", "--expect", "end"), scenario="shapes_default")
        req = fake.chat_requests()[-1] if fake.chat_requests() else None
        body = req.body if req else {}
        ok = (r.rc == 0 and req is not None and req.method == "POST" and req.path == "/v1/chat/completions"
              and req.headers.get("authorization") == f"Bearer {FAKE_KEY}"
              and req.headers.get("content-type", "").split(";")[0].strip().lower() == "application/json"
              and bool(req.headers.get("user-agent")) and isinstance(body, dict)
              and body.get("stream") is True and body.get("max_tokens") == 400
              and abs(body.get("temperature", 0) - 0.6) < 1e-9 and body.get("thinking") == {"type": "disabled"}
              and "tools" not in body and "tool_choice" not in body
              and body["messages"][0]["role"] == "system" and body["messages"][-1]["role"] == "user"
              and r.text() == "今天天气很好。")
        hdr = dict(req.headers) if req else {}
        record("shapes", "default_post_headers_body", ok, path=req.path if req else None,
               header_names=sorted(hdr), user_agent=hdr.get("user-agent"), accept=hdr.get("accept"),
               body_keys=list(body) if isinstance(body, dict) else None, text=r.text())
        record("shapes", "no_expect_no_accept_encoding_content_length",
               req is not None and "expect" not in hdr and "accept-encoding" not in hdr
               and hdr.get("accept") == "text/event-stream" and hdr.get("content-length", "").isdigit()
               and "transfer-encoding" not in hdr and hdr.get("connection", "").lower() != "close",
               headers={k: v for k, v in hdr.items() if k != "authorization"})
    with Fake() as fake:
        fake.default_reply = Reply(text="好的")
        r = run_tool(tool, fake_args(fake, "chat", "--warm-first", "--prewarm", "1", "--model", "bb-custom-model",
                                     "--max-tokens", "123", "--temperature", "0.25", "--thinking", "enabled",
                                     "--expect", "end", path="/bbproxy/v1/chat/completions"),
                     scenario="shapes_custom")
        req = fake.chat_requests()[-1] if fake.chat_requests() else None
        body = req.body if req else {}
        keys = {x.headers["authorization"] for x in fake.requests if "authorization" in x.headers}
        gets = [g.path for g in fake.models_requests()]
        ok = (r.rc == 0 and req is not None and req.path == "/bbproxy/v1/chat/completions"
              and req.headers.get("authorization") == f"Bearer {FAKE_KEY}" and body.get("model") == "bb-custom-model"
              and body.get("max_tokens") == 123 and abs(body.get("temperature", 0) - 0.25) < 1e-9
              and body.get("thinking") == {"type": "enabled"} and body.get("reasoning_effort") == "low"
              and keys == {f"Bearer {FAKE_KEY}"} and gets == ["/bbproxy/v1/models"])
        record("shapes", "custom_settings_and_models_path", ok, chat_path=req.path if req else None,
               models_gets=gets, n_keys=len(keys), body_model=body.get("model"), thinking=body.get("thinking"))
    with Fake() as fake:
        fake.default_reply = Reply(text="好")
        tools_file = OUT_DIR / "body" / "m1_tools.tools.json"
        ok_all = True
        seen = {}
        for choice in ("auto", "none"):
            r = run_tool(tool, fake_args(fake, "chat", "--prewarm", "0", "--tools", str(tools_file),
                                         "--tool-choice", choice, "--expect", "end"), scenario=f"shapes_tools_{choice}")
            b = fake.chat_requests()[-1].body
            seen[choice] = (b.get("tool_choice"), sorted(t["function"]["name"] for t in b.get("tools", [])))
            ok_all = ok_all and r.rc == 0 and b.get("tool_choice") == choice and len(b.get("tools", [])) == 2
        record("shapes", "tools_and_tool_choice", ok_all, seen=seen)


# ---------------------------------------------------------------------------
# bounds: the §4.8.5 table and the failure classes
# ---------------------------------------------------------------------------


def group_bounds(tool: str) -> None:
    # stall retried (test_llm_upstream.py:668-680): 2nd request < FT + 2.5 s after the 1st; design FT + 0 s
    with Fake() as fake:
        fake.script(Reply(text="这句不该出现", stall_after_headers_s=20), Reply(text="第二次回答"))
        r = run_tool(tool, fake_args(fake, "chat", *faults("--expect", "end")), scenario="bound_stall_retried")
        chats = fake.chat_requests()
        gap = chats[1].t - chats[0].t if len(chats) >= 2 else None
        closed = fake.conn_closed(chats[0].conn_id) if chats else False
        st = r.stats()
        record("bounds", "stall_retried", r.rc == 0 and len(chats) == 2 and gap is not None and gap < FT + 2.5
               and r.text() == "第二次回答" and chats[1].body == chats[0].body and closed and st.get("stalled")
               and st.get("attempts") == 2,
               n_requests=len(chats), gap_s=round(gap, 3) if gap else None, bound_s=FT + 2.5, design_s=FT,
               text=r.text(), first_conn_closed=closed, aborted_first=chats[0].aborted if chats else None)
    # persistent stall (:683-693): < 3·FT + 6 s; design 3·FT + 2 s
    with Fake() as fake:
        fake.default_reply = Reply(text="这句不该出现", stall_after_headers_s=30)
        r = run_tool(tool, fake_args(fake, "chat", *faults("--expect", "failed")), scenario="bound_persistent_stall")
        chats = fake.chat_requests()
        t_fail, item = r.terminal()
        dt = t_fail - chats[0].t if t_fail and chats else None
        record("bounds", "persistent_stall", r.rc == 0 and len(chats) == 3 and dt is not None and dt < 3 * FT + 6
               and item["error"] == "stall" and r.text() == "",
               n_requests=len(chats), fail_after_first_s=round(dt, 3) if dt else None, bound_s=3 * FT + 6,
               design_s=3 * FT + 2, error=item and item.get("error"),
               gaps_s=[round(chats[i + 1].t - chats[i].t, 3) for i in range(len(chats) - 1)])
    # persistent 503 (:639-651): ≤ 3 requests, < 10 s; design 3 requests, 1 + 2 s backoff
    with Fake() as fake:
        fake.default_reply = Reply(status=503)
        r = run_tool(tool, fake_args(fake, "chat", *faults("--expect", "failed")), scenario="bound_persistent_503")
        chats = fake.chat_requests()
        t_fail, item = r.terminal()
        dt = t_fail - chats[0].t if t_fail and chats else None
        conns = {c.conn_id for c in chats}
        record("bounds", "persistent_503", r.rc == 0 and 2 <= len(chats) <= 3 and dt is not None and dt < 10.0
               and item["error"].startswith("http 503"),
               n_requests=len(chats), fail_after_first_s=round(dt, 3) if dt else None, bound_s=10.0, design_s=3.0,
               error=item and item.get("error"), connections=len(conns),
               gaps_s=[round(chats[i + 1].t - chats[i].t, 3) for i in range(len(chats) - 1)])
    # no headers (:743-753): < 3·TOTAL + 8 s; design 3·TOTAL + 3 s
    with Fake() as fake:
        fake.default_reply = Reply(text="太迟了", first_delay_s=20)
        r = run_tool(tool, fake_args(fake, "chat", *faults("--expect", "failed")), scenario="bound_no_headers")
        chats = fake.chat_requests()
        t_fail, item = r.terminal()
        dt = t_fail - chats[0].t if t_fail and chats else None
        record("bounds", "no_headers", r.rc == 0 and 1 <= len(chats) <= 3 and dt is not None
               and dt < 3 * TOTAL + 8 and r.text() == "",
               n_requests=len(chats), fail_after_first_s=round(dt, 3) if dt else None, bound_s=3 * TOTAL + 8,
               design_s=3 * TOTAL + 3, error=item and item.get("error"))
    # unreachable (:775-787): < 15 s; design ≈ 3 s (1 + 2 s backoff, connection refused at once)
    dead = free_port()
    r = run_tool(tool, ["chat", "--origin", f"http://127.0.0.1:{dead}", "--path", "/v1/chat/completions",
                        "--key-env", KEY_ENV, *faults("--expect", "failed")], scenario="bound_unreachable")
    t_fail, item = r.terminal()
    dt = t_fail - r.t0 if t_fail else None
    record("bounds", "unreachable", r.rc == 0 and dt is not None and dt < 15.0 and r.stats().get("attempts") == 3,
           fail_after_start_s=round(dt, 3) if dt else None, bound_s=15.0, design_s=3.0,
           error=item and item.get("error"), attempts=r.stats().get("attempts"))
    # total timeout after content (:727-740): < TOTAL + 3 s, no retry; design TOTAL
    with Fake() as fake:
        full = "一二三四五六七八九十一二三四"
        fake.default_reply = Reply(text=full, chunk_delay_s=1.0)
        r = run_tool(tool, fake_args(fake, "chat", *faults("--expect", "failed")), scenario="bound_total_after_content")
        chats = fake.chat_requests()
        t_fail, item = r.terminal()
        dt = t_fail - chats[0].t if t_fail and chats else None
        sent = r.text()
        time.sleep(2.5)
        n_after = len(fake.chat_requests())
        record("bounds", "total_after_content", r.rc == 0 and dt is not None and dt < TOTAL + 3.0 and len(chats) == 1
               and n_after == 1 and sent and full.startswith(sent) and sent != full,
               fail_after_first_s=round(dt, 3) if dt else None, bound_s=TOTAL + 3.0, design_s=TOTAL,
               sent=sent, n_requests=n_after, error=item and item.get("error"))
    # transient statuses retried with the identical body (:620-636)
    for status in (429, 500, 502, 503, 504):
        with Fake() as fake:
            fake.script(Reply(status=status), Reply(text="重试成功了"))
            r = run_tool(tool, fake_args(fake, "chat", *faults("--expect", "end")), scenario=f"retry_{status}")
            chats = fake.chat_requests()
            record("bounds", f"transient_{status}_retried", r.rc == 0 and len(chats) == 2
                   and chats[1].body == chats[0].body and r.text() == "重试成功了"
                   and chats[1].conn_id == chats[0].conn_id,
                   n_requests=len(chats), gap_s=round(chats[1].t - chats[0].t, 3) if len(chats) == 2 else None,
                   same_connection=len(chats) == 2 and chats[1].conn_id == chats[0].conn_id)
    # client errors: no retry, < 3 s (:654-665)
    for status in (400, 401):
        with Fake() as fake:
            fake.default_reply = Reply(status=status, error_body='{"error":{"message":"no","type":"invalid_request_error"}}')
            r = run_tool(tool, fake_args(fake, "chat", *faults("--expect", "failed")), scenario=f"client_{status}")
            chats = fake.chat_requests()
            t_fail, item = r.terminal()
            dt = t_fail - chats[0].t if t_fail and chats else None
            time.sleep(1.0)
            record("bounds", f"client_{status}_not_retried", r.rc == 0 and len(fake.chat_requests()) == 1
                   and dt is not None and dt < 3.0 and item["error"].startswith(f"http {status}: {{\"error\""),
                   n_requests=len(fake.chat_requests()), fail_after_first_s=round(dt, 3) if dt else None,
                   error=item and item.get("error"))
    # in-stream error after content: llm_error, text stays, no retry (:696-711)
    with Fake() as fake:
        fake.default_reply = Reply(raw_sse=[sse({"role": "assistant", "content": ""}), sse({"content": "我先说"}),
                                            sse_obj({"error": {"message": "upstream exploded", "type": "server_error"}})],
                                   chunk_delay_s=0.03)
        r = run_tool(tool, fake_args(fake, "chat", *faults("--expect", "failed")), scenario="in_stream_error")
        time.sleep(1.0)
        _, item = r.terminal()
        record("bounds", "in_stream_error_not_retried", r.rc == 0 and r.text() == "我先说"
               and len(fake.chat_requests()) == 1 and item["error"].startswith("llm error: "),
               text=r.text(), n_requests=len(fake.chat_requests()), error=item and item.get("error"))
    # EOF after content: Failed, no replay (:714-724)
    with Fake() as fake:
        fake.default_reply = Reply(text="前半句已经说出去了后半句", close_mid_stream=True)
        r = run_tool(tool, fake_args(fake, "chat", *faults("--expect", "failed")), scenario="eof_after_content")
        time.sleep(1.0)
        _, item = r.terminal()
        record("bounds", "eof_after_content_failed", r.rc == 0 and r.text() == "前半句已"
               and len(fake.chat_requests()) == 1,
               text=r.text(), n_requests=len(fake.chat_requests()), error=item and item.get("error"))
    # EOF before anything was parsed: retried (plan §4.8.5 retried classes)
    with Fake() as fake:
        fake.script(Reply(text="不该出现", stall_after_headers_s=5), Reply(text="重连成功"))

        def drop_soon() -> None:
            try:
                fake.wait_chat(1, 10)
            except TimeoutError:
                return
            time.sleep(0.5)
            fake.disconnect_all()

        threading.Thread(target=drop_soon, daemon=True).start()
        r = run_tool(tool, fake_args(fake, "chat", *faults("--expect", "end")), scenario="eof_before_content")
        chats = fake.chat_requests()
        st = r.stats()
        record("bounds", "eof_before_content_retried", r.rc == 0 and len(chats) == 2 and r.text() == "重连成功"
               and not st.get("stalled") and st.get("attempts") == 2,
               n_requests=len(chats), gap_s=round(chats[1].t - chats[0].t, 3) if len(chats) == 2 else None,
               stalled=st.get("stalled"), text=r.text())
    # empty completion: End without retry (:613-617)
    with Fake() as fake:
        fake.default_reply = Reply(text="")
        r = run_tool(tool, fake_args(fake, "chat", *faults("--expect", "end")), scenario="empty_completion")
        time.sleep(1.0)
        record("bounds", "empty_completion_end_no_retry", r.rc == 0 and r.text() == "" and len(fake.chat_requests()) == 1,
               n_requests=len(fake.chat_requests()))


# ---------------------------------------------------------------------------
# first-token deadline: from the headers, stopped only by content or a tool fragment
# ---------------------------------------------------------------------------


def group_ft(tool: str) -> None:
    total = "6"
    base = ["--ft", str(FT), "--total", total, "--prewarm", "0"]
    with Fake() as fake:
        fake.default_reply = Reply(text="头来晚了", first_delay_s=2.5)  # headers 2.5 s > FT, < TOTAL
        r = run_tool(tool, fake_args(fake, "chat", *base, "--expect", "end"), scenario="ft_counts_from_headers")
        st = r.stats()
        record("ft", "deadline_counts_from_headers", r.rc == 0 and len(fake.chat_requests()) == 1
               and not st.get("stalled") and r.text() == "头来晚了",
               headers_ms=st.get("headers_ms"), first_content_ms=st.get("first_content_ms"), stalled=st.get("stalled"))
    with Fake() as fake:
        raw = Reply(raw_sse=[": keep-alive\n\n", sse({"role": "assistant", "content": ""}),
                             sse({"content": None, "reasoning_content": "想一想"}), ": still\n\n",
                             sse({"reasoning_content": "再想想"}), sse({"content": "晚了"}), sse({}, "stop"), DONE],
                    chunk_delay_s=0.5)
        fake.script(raw, Reply(text="重试的回答"))
        r = run_tool(tool, fake_args(fake, "chat", *base, "--expect", "end"), scenario="ft_not_stopped_by_comments")
        chats = fake.chat_requests()
        st = r.stats()
        record("ft", "not_stopped_by_comment_role_reasoning", r.rc == 0 and len(chats) == 2 and st.get("stalled")
               and r.text() == "重试的回答",
               n_requests=len(chats), gap_s=round(chats[1].t - chats[0].t, 3) if len(chats) == 2 else None,
               text=r.text())
    with Fake() as fake:
        fake.default_reply = Reply(chunks=[("先", 2.5), "后"])  # first content at once, then a 2.5 s gap
        r = run_tool(tool, fake_args(fake, "chat", *base, "--expect", "end"), scenario="ft_stopped_by_content")
        st = r.stats()
        record("ft", "stopped_by_content", r.rc == 0 and len(fake.chat_requests()) == 1 and not st.get("stalled")
               and r.text() == "先后", text=r.text(), stalled=st.get("stalled"))
    with Fake() as fake:
        fake.default_reply = Reply(raw_sse=[frag(0, "call_x", "set_emotion", ""), frag(0, arguments='{"emotion":'),
                                            frag(0, arguments=' "happy"}'), sse({}, "tool_calls"), DONE],
                                   chunk_delay_s=2.0)  # every gap after the first fragment > FT
        # five blocks 2 s apart: TOTAL 12 so only the first-token deadline is under test
        r = run_tool(tool, fake_args(fake, "chat", "--ft", str(FT), "--total", "12", "--prewarm", "0",
                                     "--expect", "tool_calls"), scenario="ft_stopped_by_tool")
        st = r.stats()
        _, item = r.terminal()
        record("ft", "stopped_by_tool_fragment", r.rc == 0 and len(fake.chat_requests()) == 1 and not st.get("stalled")
               and item and item["calls"] == [{"id": "call_x", "name": "set_emotion", "arguments": '{"emotion": "happy"}'}],
               calls=item and item.get("calls"), stalled=st.get("stalled"))


# ---------------------------------------------------------------------------
# abort, connection reuse, warms
# ---------------------------------------------------------------------------

LONG = Reply(text="这是一个很长很长的回答，" * 8, chunk_delay_s=0.3)


def group_abort(tool: str) -> None:
    with Fake() as fake:
        fake.default_reply = LONG
        r = run_tool(tool, fake_args(fake, "abort", "--abort-after-ms", "800", "--abort-close", "--prewarm", "1",
                                     "--expect", "failed"), scenario="abort_in_flight")
        wait_ended(fake)
        chats = fake.chat_requests()
        closed = fake.conn_closed(chats[0].conn_id) if chats else False
        st = r.stats()
        record("abort", "fake_records_abort", r.rc == 0 and len(chats) == 1 and chats[0].aborted and closed
               and st.get("produced") and st.get("error") == "aborted" and not fake.models_requests(),
               aborted=chats[0].aborted if chats else None, conn_closed=closed, text_before_abort=r.text(),
               models_gets=len(fake.models_requests()))
    with Fake() as fake:
        fake.default_reply = Reply(status=503)
        r = run_tool(tool, fake_args(fake, "abort", "--abort-after-ms", "400", *faults("--expect", "failed")),
                     scenario="abort_during_backoff")
        time.sleep(3.0)
        st = r.stats()
        record("abort", "abort_during_backoff_no_retry", r.rc == 0 and len(fake.chat_requests()) == 1
               and st.get("attempts") == 1 and st.get("error") == "aborted",
               n_requests=len(fake.chat_requests()), attempts=st.get("attempts"))
    with Fake() as fake:
        fake.script(LONG, Reply(text="好的"))
        r = run_tool(tool, fake_args(fake, "abort", "--abort-after-ms", "800", "--prewarm", "1", "--then-chat",
                                     "--gap-ms", "300", "--expect", "failed"), scenario="post_abort_warm_no_waiter")
        reqs = fake.requests
        chats = fake.chat_requests()
        gets = fake.models_requests()
        st1, st3 = r.stats("chat1"), r.stats("chat3")
        lead = None
        if len(chats) >= 2:
            c = conn_by_id(fake, chats[1].conn_id)
            lead = chats[1].t - c.opened_at if c else None
        record("abort", "post_abort_warm_when_no_chat_waits",
               r.rc == 0 and len(gets) == 1 and st1.get("post_abort_warm") and len(chats) == 2
               and gets[0].t > chats[0].t and gets[0].conn_id != chats[0].conn_id
               and chats[1].conn_id == gets[0].conn_id and st3.get("reused_socket") and lead is not None and lead >= 0.1,
               order=[(x.method, x.path, x.conn_id) for x in reqs], chat3_lead_s=round(lead, 3) if lead else None,
               chat1_post_abort_warm=st1.get("post_abort_warm"), chat3_reused=st3.get("reused_socket"))
    with Fake() as fake:
        fake.script(LONG, Reply(text="等待的回答"))
        r = run_tool(tool, fake_args(fake, "abort", "--abort-after-ms", "800", "--prewarm", "1", "--waiting-chat",
                                     "--expect", "failed"), scenario="post_abort_warm_chat_waiting")
        chats = fake.chat_requests()
        st1, st2 = r.stats("chat1"), r.stats("chat2")
        waiting = [j for _, j in r.lines if isinstance(j, dict) and "chats_waiting" in j]
        record("abort", "no_post_abort_warm_while_chat_waits",
               r.rc == 0 and not fake.models_requests() and not st1.get("post_abort_warm") and len(chats) == 2
               and r.text("chat2") == "等待的回答" and not st2.get("reused_socket")
               and waiting and waiting[0]["chats_waiting"] == 1,
               models_gets=len(fake.models_requests()), chat2_reused=st2.get("reused_socket"),
               chat2_mutex_wait_ms=st2.get("mutex_wait_ms"), chats_waiting=waiting[0]["chats_waiting"] if waiting else None)
    with Fake() as fake:
        fake.default_reply = LONG
        r = run_tool(tool, fake_args(fake, "abort", "--abort-after-ms", "800", "--prewarm", "1", "--abort-close",
                                     "--expect", "failed"), scenario="abort_close_no_warm")
        record("abort", "close_abort_sends_no_warm", r.rc == 0 and not fake.models_requests()
               and not r.stats().get("post_abort_warm"), models_gets=len(fake.models_requests()))
    with Fake() as fake:
        fake.default_reply = LONG
        r = run_tool(tool, fake_args(fake, "abort", "--abort-after-ms", "800", "--prewarm", "0", "--expect", "failed"),
                     scenario="abort_prewarm0_no_warm")
        record("abort", "prewarm0_abort_sends_no_warm", r.rc == 0 and not fake.models_requests()
               and [(x.method, x.path) for x in fake.requests if not x.is_chat] == [],
               non_chat=[(x.method, x.path) for x in fake.requests if not x.is_chat])
    with Fake() as fake:
        fake.default_reply = LONG
        r = run_tool(tool, fake_args(fake, "abort", "--abort-waiting", "--prewarm", "1", "--expect", "failed"),
                     scenario="abort_while_waiting_for_mutex")
        st2 = r.stats("chat2")
        before = [j["chats_waiting"] for _, j in r.lines if isinstance(j, dict) and "chats_waiting" in j]
        after = [j["chats_waiting_after"] for _, j in r.lines if isinstance(j, dict) and "chats_waiting_after" in j]
        _, item2 = r.terminal("chat2")
        record("abort", "abort_while_waiting_sends_nothing_and_releases_count",
               r.rc == 0 and len(fake.chat_requests()) == 1 and before == [1] and after == [0]
               and item2 and item2.get("error") == "aborted" and st2.get("attempts") == 0
               and r.terminal("chat1")[1]["type"] == "end" and not fake.models_requests(),
               n_requests=len(fake.chat_requests()), chats_waiting_before=before, chats_waiting_after=after,
               chat2_attempts=st2.get("attempts"), chat2_mutex_wait_ms=st2.get("mutex_wait_ms"))


def group_reuse(tool: str) -> None:
    with Fake() as fake:
        fake.default_reply = Reply(text="好的。")
        r = run_tool(tool, fake_args(fake, "chat", "--warm-first", "--gap-ms", "200", "--prewarm", "1",
                                     "--expect", "end"), scenario="reuse_warm_then_chat")
        gets, chats = fake.models_requests(), fake.chat_requests()
        conns = fake.connections()
        lead = chats[0].t - conn_by_id(fake, chats[0].conn_id).opened_at if chats else None
        record("reuse", "warm_then_chat_one_connection", r.rc == 0 and len(gets) == 1 and len(chats) == 1
               and gets[0].conn_id == chats[0].conn_id and len(conns) == 1 and r.stats("chat1").get("reused_socket")
               and r.stats("warm").get("http_status") == 200 and lead is not None and lead >= 0.1,
               connections=len(conns), chat_lead_s=round(lead, 3) if lead else None,
               warm_status=r.stats("warm").get("http_status"))
    with Fake() as fake:
        fake.default_reply = Reply(text="第一句回答。")
        r = run_tool(tool, fake_args(fake, "chat", "--chats", "2", "--gap-ms", "300", "--prewarm", "0",
                                     "--expect", "end"), scenario="reuse_chat_then_chat")
        chats = fake.chat_requests()
        conns = fake.connections()
        record("reuse", "chat_read_to_terminator_then_chat_reuses", r.rc == 0 and len(chats) == 2
               and chats[0].conn_id == chats[1].conn_id and len(conns) == 1
               and all(c.completed and not c.aborted for c in chats) and r.stats("chat2").get("reused_socket")
               and not r.stats("chat1").get("reused_socket"),
               connections=len(conns), completed=[c.completed for c in chats], aborted=[c.aborted for c in chats],
               chat2_reused=r.stats("chat2").get("reused_socket"))
    with Fake() as fake:
        fake.default_reply = Reply(text="好的。")
        # the upstream closes the idle socket between the warm and the chat: httplib's socket_reusable()
        # sees it readable (EOF) and connects again without a failed attempt
        def drop_after_warm() -> None:
            try:
                fake.wait_for(lambda rs: any(x.method == "GET" for x in rs), 10)
            except TimeoutError:
                return
            time.sleep(0.3)
            fake.disconnect_all()

        threading.Thread(target=drop_after_warm, daemon=True).start()
        r = run_tool(tool, fake_args(fake, "chat", "--warm-first", "--gap-ms", "1200", "--prewarm", "1",
                                     "--expect", "end"), scenario="reuse_dead_idle_socket")
        gets, chats = fake.models_requests(), fake.chat_requests()
        st = r.stats("chat1")
        record("reuse", "dead_idle_socket_reconnects_without_retry", r.rc == 0 and len(chats) == 1 and len(gets) == 1
               and chats[0].conn_id != gets[0].conn_id and st.get("attempts") == 1 and not st.get("reused_socket"),
               attempts=st.get("attempts"), reused=st.get("reused_socket"))


def group_warm(tool: str) -> None:
    with Fake() as fake:
        fake.default_reply = LONG
        r = run_tool(tool, fake_args(fake, "warm", "--during-chat", "--prewarm", "1", "--expect", "failed"),
                     scenario="trylock_warm_skipped")
        warm = [j for _, j in r.items("warm")]
        record("warm", "trylock_warm_skipped_while_chat_holds_mutex", r.rc == 0 and not fake.models_requests()
               and warm and warm[0].get("error") == "busy" and r.terminal("chat1")[1]["type"] == "end",
               warm=warm[:1], models_gets=len(fake.models_requests()))
    with Fake() as fake:
        fake.default_reply = Reply(text="好的")
        r = run_tool(tool, fake_args(fake, "warm", "--prewarm", "0", "--then-chat", "--expect", "failed"),
                     scenario="warm_prewarm0")
        non_chat = [(x.method, x.path) for x in fake.requests if not x.is_chat]
        warm = [j for _, j in r.items("warm")]
        record("warm", "prewarm0_zero_non_chat_requests", r.rc == 0 and non_chat == [] and len(fake.chat_requests()) == 1
               and warm and warm[0].get("error") == "disabled", non_chat=non_chat, warm=warm[:1])
    with Fake() as fake:
        r = run_tool(tool, fake_args(fake, "warm", "--prewarm", "1", "--expect", "end", "--models-path", "/v1/models"),
                     scenario="warm_plain")
        gets = fake.models_requests()
        hdr = dict(gets[0].headers) if gets else {}
        record("warm", "warm_get_models_with_key_and_ua", r.rc == 0 and len(gets) == 1 and gets[0].path == "/v1/models"
               and hdr.get("authorization") == f"Bearer {FAKE_KEY}" and hdr.get("user-agent") == "curl/8.0",
               header_names=sorted(hdr), status=r.stats("warm").get("http_status"))


def group_tls(tool: str) -> None:
    # ONE GET to the provider's /models through LlmClient's httplib client (the try-lock warm path), with
    # --no-key: no Authorization header, no user data.  Only the HTTP status is reported.
    r = run_tool(tool, ["warm", "--origin", "https://opencode.ai", "--path", "/inference/openai/v1/chat/completions",
                        "--models-path", "/inference/openai/v1/models", "--no-key", "--prewarm", "1"],
                 timeout=30, scenario="tls_smoke")
    st = r.stats("warm")
    record("tls", "tls_handshake_and_ca_store", r.rc == 0 and st.get("http_status", 0) > 0,
           http_status=st.get("http_status"), error=st.get("error") or None)


def group_spec(tool: str) -> None:
    # plan R11: a speculative stream has no consumer before adoption, so its first-token deadline is first
    # checked by the next() at adoption.  --first-next-ms holds the first next() back like a late adoption.
    base = ["--ft", str(FT), "--total", "6", "--prewarm", "0", "--first-next-ms", "3000"]
    with Fake() as fake:
        fake.script(Reply(text="这句不该出现", stall_after_headers_s=20), Reply(text="采用后的重试"))
        r = run_tool(tool, fake_args(fake, "chat", *base, "--expect", "end"), scenario="spec_adoption_stall")
        chats = fake.chat_requests()
        gap = chats[1].t - chats[0].t if len(chats) == 2 else None
        st = r.stats()
        record("spec", "stall_detected_at_late_adoption", r.rc == 0 and len(chats) == 2 and gap is not None
               and 2.9 <= gap < 3.6 and st.get("stalled") and st.get("attempts") == 2 and r.text() == "采用后的重试",
               gap_s=round(gap, 3) if gap else None, expected_s="3.0 (the first next()), not FT",
               stalled=st.get("stalled"), text=r.text())
    with Fake() as fake:
        fake.default_reply = Reply(text="先到的内容在采用时整段交付。")
        r = run_tool(tool, fake_args(fake, "chat", *base, "--expect", "end"), scenario="spec_adoption_queued")
        st = r.stats()
        texts = [j for t, j in r.items("chat1") if j["type"] == "text"]
        record("spec", "content_before_adoption_queued_no_stall", r.rc == 0 and len(fake.chat_requests()) == 1
               and not st.get("stalled") and r.text() == "先到的内容在采用时整段交付。"
               and texts and texts[0]["t_ms"] >= 2900,
               first_item_ms=texts[0]["t_ms"] if texts else None, first_content_ms=st.get("first_content_ms"),
               stalled=st.get("stalled"))


# ---------------------------------------------------------------------------
# review fixes (LLM-R1..R4): Python parity of the first-token rule, the post-[DONE] drain, the
# LlmStreams / BodyFn contract, thread races, the post-abort warm after a cut connect
# ---------------------------------------------------------------------------


class Blackhole:
    """A local port whose TCP connects hang: a listener with backlog 0 that never accepts, its one queue
    slot taken by a filler connection, so the kernel drops every further SYN (no packet leaves the host)."""

    def __enter__(self) -> "Blackhole":
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(0)
        self.port = self.srv.getsockname()[1]
        self.filler = socket.socket()
        self.filler.setblocking(False)
        self.filler.connect_ex(("127.0.0.1", self.port))
        time.sleep(0.1)
        return self

    def __exit__(self, *exc: Any) -> None:
        self.filler.close()
        self.srv.close()


class HoldGetProxy:
    """A TCP proxy in front of a FakeLLM.  A connection whose request starts with ``GET`` (the post-abort
    warm) is held for ``hold_s`` before it is forwarded, or until the client closes it; every other
    connection is forwarded at once.  The FakeLLM itself is reused unchanged."""

    def __init__(self, upstream_port: int, hold_s: float = 10.0):
        self.upstream_port, self.hold_s = upstream_port, hold_s
        self.events: list[tuple[float, str]] = []
        self.srv = socket.socket()
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(16)
        self.port = self.srv.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def close(self) -> None:
        self.srv.close()

    def kinds(self) -> list[str]:
        return [k for _, k in self.events]

    def _accept(self) -> None:
        while True:
            try:
                c, _ = self.srv.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(c,), daemon=True).start()

    @staticmethod
    def _pump(src: socket.socket, dst: socket.socket) -> None:
        try:
            while True:
                d = src.recv(65536)
                if not d:
                    break
                dst.sendall(d)
        except OSError:
            pass
        for s in (src, dst):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _serve(self, c: socket.socket) -> None:
        try:
            first = c.recv(65536)
        except OSError:
            first = b""
        if not first:
            c.close()
            return
        if first.startswith(b"GET "):
            self.events.append((time.monotonic(), "get_held"))
            c.settimeout(0.05)
            deadline = time.monotonic() + self.hold_s
            while time.monotonic() < deadline:
                try:
                    d = c.recv(65536)
                except socket.timeout:
                    continue
                except OSError:
                    d = b""
                if not d:
                    self.events.append((time.monotonic(), "client_closed_during_hold"))
                    c.close()
                    return
                first += d
            self.events.append((time.monotonic(), "get_forwarded"))
            c.settimeout(None)
        u = socket.create_connection(("127.0.0.1", self.upstream_port))
        u.sendall(first)
        t = threading.Thread(target=self._pump, args=(u, c), daemon=True)
        t.start()
        self._pump(c, u)
        t.join(5)
        c.close()
        u.close()


async def _py_stream(port: int, ft: float, total: float) -> dict[str, Any]:
    # the real DeepSeekLLM.stream() over HTTP: the Python side of the first-token parity runs
    s = Settings(llm_api_key=FAKE_KEY, llm_url=f"http://127.0.0.1:{port}/v1/chat/completions",
                 llm_first_token_timeout_s=ft, llm_total_timeout_s=total, llm_prewarm=False)
    llm = DeepSeekLLM(s)
    texts: list[str] = []
    err = None
    try:
        async for d in llm.stream([{"role": "user", "content": "你好"}], []):
            if d.text:
                texts.append(d.text)
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    await llm.close()
    return {"texts": texts, "error": err}


def ft_soft_cases() -> list[tuple[str, list[Reply], str]]:
    role = sse({"role": "assistant", "content": ""})
    think = sse({"content": None, "reasoning_content": "想"})
    answer = [sse({"content": "答案"}), sse({}, "stop"), DONE]
    line = 'data: {"choices":[{"index":0,"delta":{"reasoning_content":"一二三四五六七八九十"}}]}'
    step = (len(line) + 9) // 10
    partial = [line[i:i + step] for i in range(0, len(line), step)] + ["\n\n"]
    retry = Reply(text="重试的回答")
    return [
        # the review's case: 60 reasoning chunks 50 ms apart run 1.5 s past FT; Python answers
        ("reasoning_50ms_past_ft", [Reply(raw_sse=[role] + [think] * 60 + answer, chunk_delay_s=0.05), retry],
         "no stall"),
        # a proxy's keep-alive comments faster than 10 Hz
        ("comments_50ms_past_ft", [Reply(raw_sse=[role] + [": keep-alive\n\n"] * 60 + answer, chunk_delay_s=0.05),
                                   retry], "no stall"),
        # lines until 2.0 s, then bytes that complete no line: the stall comes 100 ms after the last line
        ("lines_then_partial_line", [Reply(raw_sse=[role] + [think] * 40 + partial + answer, chunk_delay_s=0.05),
                                     retry], "stall at ~2.1 s"),
        # lines 200 ms apart: the deadline itself (1.5 s) is the stall
        ("reasoning_200ms", [Reply(raw_sse=[role] + [think] * 20 + answer, chunk_delay_s=0.2), retry],
         "stall at ~1.5 s"),
    ]


def group_ft_soft(tool: str) -> None:
    # LLM-R1: the first-token rule against the real Python client on the same FakeLLM script
    ft, total = FT, 8.0
    for name, replies, expect in ft_soft_cases():
        with Fake() as fake:
            fake.script(*replies)
            r = run_tool(tool, fake_args(fake, "chat", "--ft", str(ft), "--total", str(total), "--prewarm", "0"),
                         scenario=f"ft_soft_{name}")
            chats = fake.chat_requests()
            cpp = {"text": r.text(), "terminal": (r.terminal()[1] or {}).get("type"), "requests": len(chats),
                   "gap_s": round(chats[1].t - chats[0].t, 3) if len(chats) >= 2 else None,
                   "stalled": r.stats().get("stalled")}
        with Fake() as fake:
            fake.script(*replies)
            py_out = asyncio.run(_py_stream(fake.port, ft, total))
            chats = fake.chat_requests()
            py = {"text": "".join(py_out["texts"]), "error": py_out["error"], "requests": len(chats),
                  "gap_s": round(chats[1].t - chats[0].t, 3) if len(chats) >= 2 else None}
        same = (r.rc == 0 and cpp["terminal"] == "end" and py["error"] is None and cpp["text"] == py["text"]
                and cpp["requests"] == py["requests"])
        if expect == "no stall":
            ok = same and cpp["requests"] == 1 and cpp["text"] == "答案" and not cpp["stalled"]
        else:
            want = 2.1 if "2.1" in expect else 1.5
            ok = (same and cpp["requests"] == 2 and cpp["text"] == "重试的回答" and cpp["stalled"]
                  and cpp["gap_s"] is not None and py["gap_s"] is not None and abs(cpp["gap_s"] - py["gap_s"]) < 0.25
                  and abs(cpp["gap_s"] - want) < 0.3)
        record("ft_soft", name, ok, expect=expect, cpp=cpp, py=py)
    # Lines keep coming with no content until TOTAL (reachable only through the 100 ms rule): Python's
    # capped line wait times out at TOTAL and raises FirstContentTimeout, a stall retried at once, then
    # after 2 s, then llm_error.  Every attempt gets the same 4 s of keep-alive comments; TOTAL = 2.5 s.
    total = 2.5
    reply = Reply(raw_sse=[sse({"role": "assistant", "content": ""})] + [": keep-alive\n\n"] * 80 + [DONE],
                  chunk_delay_s=0.05)
    with Fake() as fake:
        fake.default_reply = reply
        r = run_tool(tool, fake_args(fake, "chat", "--ft", str(ft), "--total", str(total), "--prewarm", "0"),
                     scenario="ft_soft_comments_past_total")
        wait_ended(fake)
        chats = fake.chat_requests()
        t_fail, item = r.terminal()
        cpp = {"terminal": item and item.get("type"), "error": item and item.get("error"), "requests": len(chats),
               "gaps_s": [round(chats[i + 1].t - chats[i].t, 3) for i in range(len(chats) - 1)],
               "fail_after_first_s": round(t_fail - chats[0].t, 3) if t_fail and chats else None,
               "stalled": r.stats().get("stalled")}
    with Fake() as fake:
        fake.default_reply = reply
        t0 = time.monotonic()
        py_out = asyncio.run(_py_stream(fake.port, ft, total))
        t1 = time.monotonic()
        wait_ended(fake)
        chats = fake.chat_requests()
        py = {"error": py_out["error"], "requests": len(chats),
              "gaps_s": [round(chats[i + 1].t - chats[i].t, 3) for i in range(len(chats) - 1)],
              "fail_after_first_s": round(t1 - chats[0].t, 3) if chats else None, "started_s": round(t1 - t0, 3)}
    ok = (r.rc == 0 and cpp["terminal"] == "failed" and cpp["error"] == "stall" and cpp["stalled"]
          and py["error"] is not None and py["error"].startswith("FirstContentTimeout")
          and cpp["requests"] == py["requests"] == 3 and len(cpp["gaps_s"]) == len(py["gaps_s"]) == 2
          and all(abs(a - b) < 0.3 for a, b in zip(cpp["gaps_s"], py["gaps_s"]))
          and cpp["fail_after_first_s"] is not None and py["fail_after_first_s"] is not None
          and abs(cpp["fail_after_first_s"] - py["fail_after_first_s"]) < 0.4)
    record("ft_soft", "comments_past_total_stall_retried_as_python", ok, total_s=total, cpp=cpp, py=py)


def group_drain(tool: str) -> None:
    # LLM-R3: the post-[DONE] drain is bounded by a chat that waits for the request mutex (kDrainMax 250 ms)
    tools_file = OUT_DIR / "body" / "drain.tools.json"
    tools_file.parent.mkdir(parents=True, exist_ok=True)
    tools_file.write_text(json.dumps(convert_tools([
        {"type": "function", "name": "set_emotion", "description": "改变表情",
         "parameters": {"type": "object", "properties": {"emotion": {"type": "string"}}, "required": ["emotion"]}},
    ]), ensure_ascii=False))
    block = (sse({"content": "我查一下"})
             + sse({"tool_calls": [{"index": 0, "id": "call_t", "type": "function",
                                    "function": {"name": "set_emotion", "arguments": "{\"emotion\": \"happy\"}"}}]})
             + DONE)
    for delay, total in ((3.0, 8.0), (10.0, 30.0)):
        with Fake() as fake:
            # one HTTP chunk carries content, the tool call and [DONE]; the chunked terminator follows `delay` s later
            fake.script(Reply(raw_sse=[block], chunk_delay_s=delay), Reply(text="第二跳的回答"))
            r = run_tool(tool, fake_args(fake, "chat", "--chats", "2", "--no-join", "--tools", str(tools_file),
                                         "--ft", str(FT), "--total", str(total), "--prewarm", "0",
                                         "--expect", "tool_calls"), scenario=f"drain_terminator_late_{int(delay)}s")
            term = [j for _, j in r.items("chat1") if j["type"] in ("tool_calls", "end", "failed")]
            c2 = [j for _, j in r.items("chat2") if j["type"] == "text"]
            wait_ms = c2[0]["t_ms"] - term[0]["t_ms"] if term and c2 else None
            chats = fake.chat_requests()
            cut_logged = "llm drain after the terminal item cut at" in r.stderr
            record("drain", f"terminator_{int(delay)}s_late_chat2_waits_at_most_kDrainMax",
                   r.rc == 0 and term and term[0]["type"] == "tool_calls" and r.text("chat2") == "第二跳的回答"
                   and wait_ms is not None and wait_ms < 600 and len(chats) == 2
                   and chats[0].conn_id != chats[1].conn_id and r.stats("chat1").get("error") == "" and cut_logged,
                   delay_s=delay, total_s=total, chat1_terminal_ms=term[0]["t_ms"] if term else None,
                   chat2_first_text_after_terminal_ms=round(wait_ms, 1) if wait_ms is not None else None,
                   bound_ms="250 (kDrainMax) + connect + first token", n_requests=len(chats),
                   connections=len({c.conn_id for c in chats}), cut_logged=cut_logged,
                   chat2_reused=r.stats("chat2").get("reused_socket"))
    with Fake() as fake:
        fake.default_reply = Reply(text="第一句回答。")
        r = run_tool(tool, fake_args(fake, "chat", "--chats", "2", "--no-join", "--prewarm", "0", "--expect", "end"),
                     scenario="drain_prompt_terminator_reuse")
        chats = fake.chat_requests()
        record("drain", "prompt_terminator_next_chat_reuses_without_join",
               r.rc == 0 and len(chats) == 2 and chats[0].conn_id == chats[1].conn_id and len(fake.connections()) == 1
               and all(c.completed and not c.aborted for c in chats) and r.stats("chat2").get("reused_socket")
               and "llm drain after the terminal item cut at" not in r.stderr,
               connections=len(fake.connections()), chat2_reused=r.stats("chat2").get("reused_socket"),
               chat2_mutex_wait_ms=r.stats("chat2").get("mutex_wait_ms"))


def group_abort_connect(tool: str) -> None:
    # LLM-R4: an abort that cuts a TCP connect lost no socket, so no post-abort warm follows it
    with Blackhole() as bh:
        r = run_tool(tool, ["abort", "--origin", f"http://127.0.0.1:{bh.port}", "--path", "/v1/chat/completions",
                            "--key-env", KEY_ENV, "--abort-after-ms", "300", "--prewarm", "1", "--ft", str(FT),
                            "--total", str(TOTAL), "--expect", "failed"], scenario="abort_during_connect_no_warm")
        st = r.stats()
        done_ms = next((j["t_ms"] for _, j in r.lines if isinstance(j, dict) and j.get("stream") == "chat1"
                        and "stats" in j), None)
        record("abort", "abort_during_connect_sends_no_post_abort_warm",
               r.rc == 0 and st.get("error") == "aborted" and not st.get("post_abort_warm") and st.get("attempts") == 1
               and done_ms is not None and done_ms < 1000,
               post_abort_warm=st.get("post_abort_warm"), thread_done_ms=round(done_ms, 1) if done_ms else None,
               attempts=st.get("attempts"), http_status=st.get("http_status"))


def run_streams(tool: str, fake_or_port: Any, scenario: str, *extra: str) -> Run:
    port = fake_or_port if isinstance(fake_or_port, int) else fake_or_port.port
    return run_tool(tool, ["streams", "--scenario", scenario, "--origin", f"http://127.0.0.1:{port}",
                           "--path", "/v1/chat/completions", "--key-env", KEY_ENV, "--ft", str(FT), "--total", "8",
                           *extra], scenario=f"streams_{scenario}")


def scenario_line(r: Run) -> dict:
    return next((j for _, j in r.lines if isinstance(j, dict) and "scenario" in j), {})


def group_streams(tool: str) -> None:
    # LLM-R2: the LlmStreams / BodyFn paths session.cpp relies on (interfaces §6.4, §12 F5, F9)
    with Fake() as fake:
        fake.default_reply = LONG
        r = run_streams(tool, fake, "close_live", "--prewarm", "1")
        wait_ended(fake)
        s, chats = scenario_line(r), fake.chat_requests()
        record("streams", "close_on_live_stream_then_start_after_close",
               r.rc == 0 and s.get("ok") and len(chats) == 1 and chats[0].aborted and not fake.models_requests(),
               tool=s, n_requests=len(chats), fake_aborted=chats[0].aborted if chats else None,
               models_gets=len(fake.models_requests()))
    with Fake() as fake:
        r = run_streams(tool, fake, "bodyfn_skip", "--prewarm", "1")
        time.sleep(0.3)
        s = scenario_line(r)
        record("streams", "bodyfn_nullopt_skipped_no_request_owner_released",
               r.rc == 0 and s.get("ok") and not fake.requests, tool=s, requests=len(fake.requests))
    with Fake() as fake:
        fake.script(LONG, Reply(text="推测的回答"))
        r = run_streams(tool, fake, "bodyfn_body", "--prewarm", "0")
        wait_ended(fake)  # the fake marks the holder aborted at its next write after the close
        s, chats = scenario_line(r), fake.chat_requests()
        record("streams", "bodyfn_body_runs_before_the_mutex_on_the_stream_thread",
               r.rc == 0 and s.get("ok") and s.get("text") == "推测的回答" and len(chats) == 2
               and chats[0].aborted and chats[1].body == chats[0].body, tool=s, n_requests=len(chats),
               holder_aborted_at_fake=chats[0].aborted if chats else None,
               same_body=len(chats) == 2 and chats[1].body == chats[0].body)
    with Fake() as fake:
        r = run_streams(tool, fake, "close_during_bodyfn", "--prewarm", "1")
        time.sleep(0.3)
        s = scenario_line(r)
        record("streams", "close_during_bodyfn_sends_nothing", r.rc == 0 and s.get("ok") and not fake.requests,
               tool=s, requests=len(fake.requests))
    with Fake() as fake:
        fake.default_reply = Reply(text="好的。")
        r = run_streams(tool, fake, "reap", "--prewarm", "1", "--log-level", "DEBUG")
        s = scenario_line(r)
        lines = [x for x in r.stderr.splitlines() if x.startswith("mark:") or "llm reap: joined" in x]
        try:
            a = lines.index("mark: reap() with a done, unjoined warm")
            b = lines.index("mark: start_chat with a done, unjoined chat")
            c = lines.index("mark: end")
            reap_log = [x for x in lines[a + 1:b] if "llm reap" in x]
            start_log = [x for x in lines[b + 1:c] if "llm reap" in x]
        except ValueError:
            reap_log, start_log = [], []
        record("streams", "reap_and_start_join_done_unjoined_streams",
               r.rc == 0 and s.get("ok") and len(reap_log) == 1 and "joined 1, registered 0" in reap_log[0]
               and len(start_log) == 1 and "joined 1, registered 1" in start_log[0],
               tool=s, reap_log=[x[x.find("llm reap"):] for x in reap_log],
               start_chat_log=[x[x.find("llm reap"):] for x in start_log])
    with Fake() as fake:
        fake.default_reply = LONG
        proxy = HoldGetProxy(fake.port, hold_s=10.0)
        try:
            r = run_streams(tool, proxy.port, "close_cuts_warm", "--prewarm", "1")
            time.sleep(0.3)
            s, chats = scenario_line(r), fake.chat_requests()
            kinds = proxy.kinds()
            record("streams", "close_cuts_post_abort_warm_in_flight",
                   r.rc == 0 and s.get("ok") and kinds[:2] == ["get_held", "client_closed_during_hold"]
                   and not fake.models_requests() and len(chats) == 1 and chats[0].aborted,
                   tool=s, proxy_events=kinds, models_gets=len(fake.models_requests()))
        finally:
            proxy.close()


def group_race(tool: str) -> None:
    # LLM-R2: thread races for the TSan build (any report exits 66 and fails the check)
    with Fake() as fake:
        fake.default_reply = Reply(text="好的。", chunk_delay_s=0.005)
        r = run_streams(tool, fake, "race_close_start", "--prewarm", "1", "--iterations", "60")
        s = scenario_line(r)
        record("race", "close_vs_start_from_two_threads", r.rc == 0 and s.get("ok"), rc=r.rc, tool=s)
    with Fake() as fake:
        fake.default_reply = Reply(text="好的。", chunk_delay_s=0.005)
        r = run_streams(tool, fake, "race_reap_start", "--prewarm", "1", "--iterations", "30")
        s = scenario_line(r)
        record("race", "reap_vs_start_from_two_threads", r.rc == 0 and s.get("ok"), rc=r.rc, tool=s)


GROUPS: dict[str, Callable[[str], None]] = {
    "unit": group_unit, "body": group_body, "sse": group_sse, "shapes": group_shapes, "bounds": group_bounds,
    "ft": group_ft, "abort": group_abort, "reuse": group_reuse, "warm": group_warm, "spec": group_spec,
    "ft_soft": group_ft_soft, "drain": group_drain, "abort_connect": group_abort_connect,
    "streams": group_streams, "race": group_race,
}


def main() -> int:
    global RUNS_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tool", required=True, help="path of echobridge-gateway-tool")
    ap.add_argument("--only", nargs="*", default=None, help=f"groups to run (default all): {list(GROUPS)}")
    ap.add_argument("--tls", action="store_true", help="also run the TLS smoke (one GET, no credentials)")
    ap.add_argument("--out", default=str(OUT_DIR / "llm_client_check"), help="output path prefix (.json/.log)")
    ap.add_argument("--runs-dir", default=str(RUNS_DIR), help="where each scenario's raw stdout/stderr go")
    args = ap.parse_args()
    RUNS_DIR = Path(args.runs_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    for name, fn in GROUPS.items():
        if args.only is None or name in args.only:
            log(f"== {name}")
            fn(os.path.expanduser(args.tool))
    if args.tls:
        log("== tls")
        group_tls(os.path.expanduser(args.tool))
    n_bad = sum(1 for r in RESULTS if not r["ok"])
    summary = {"checks": len(RESULTS), "failed": n_bad, "seconds": round(time.monotonic() - t0, 1),
               "ft_s": FT, "total_s": TOTAL}
    log(json.dumps(summary))
    Path(args.out + ".json").write_text(json.dumps({"summary": summary, "results": RESULTS}, ensure_ascii=False,
                                                   indent=1, default=str))
    Path(args.out + ".log").write_text("\n".join(LOG) + "\n")
    return 0 if n_bad == 0 and RESULTS else 1


if __name__ == "__main__":
    sys.exit(main())
