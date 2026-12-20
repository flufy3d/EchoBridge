#!/usr/bin/env python3
"""PHASE9 Phase 4 step 4b: the real-LLM continuation check (G-Q2).

Plan ``var/bench/phase9/phase4_plan.md`` rev. 4 §8.4 and §11 step 4b; contract ``phase4_interfaces.md`` rev. 4
§8.5. Orchestration only: every request body is built by the C++ ``chat_body`` inside
``echobridge-gateway-tool --llm-check chat``, every hop-0 message list by ``--preempt-eval --emit-messages``, and
every dedup decision by ``--dedup-replay`` (the C++ ``PhraseDedup``). This script builds no request body and ports
no dedup logic. It only selects lines, runs the tool, and tallies the tool's JSON.

Stages (run inside WSL from the repo root, with the venv Python):

  prepare  0. ``--voices-check config`` under the deployment env file (parsed KEY=rest, like
              scripts/phase9_gateway.sh load_env), JSON kept in memory: model, thinking, max_tokens, temperature,
              first-token and total timeouts, prewarm, origin, path, models path. Only the non-secret values are
              written; the URL is recorded as ``"url_from_settings": true`` and is never printed or written. The
              masked key field is never read.
           1. ``--preempt-eval HELDOUT --emit-messages`` (GPU, under the lock) on the whole held-out corpus, to
              know which lines have an accepted P.
           2. A stratified sample of N accepted lines (largest-remainder allocation over the corpus's category
              counts, ``random.Random(seed).sample`` inside each category), written as ``subset.jsonl``.
           3. ``--preempt-eval subset.jsonl --emit-messages messages/`` (GPU, under the lock): the exact hop-0
              messages. Checked: every line accepted, the same P and byte-identical messages as step 1.
           4. ``tools.json`` = the bench session's tools (bench_gateway.make_tools) in the OpenAI form the session
              sends (session.cpp: ``convert_tools``), verified equal to the C++ ``convert_tools`` output with a
              one-case ``--selftest`` file (0 mismatches required).
  chats    One ``--llm-check chat`` per selected line, in order, with the step-0 values, ``--key-env
           ECHOBRIDGE_LLM_API_KEY``, ``--tools tools.json --tool-choice auto``; ``--warm-first --prewarm 1`` when
           the deployment Settings have LLM_PREWARM on (the session warms its socket at session.create,
           session.cpp start_warm_locked). The key goes into the tool's environment only. Lines that already
           have a result are skipped (resume).
  resend   Re-sends ONLY the lines whose latest stream failed for an outside reason (HTTP 429 or 5xx, connect,
           first-token stall). The earlier attempt is kept as ``<id>.try<k>.chat.jsonl``.
  tally    ``--dedup-replay --manifest`` over the latest chat of every line, then the outcome / doubled / TTFT
           tally into ``p4_continuation.json`` and the per-line review table ``continuations.md``.
  all      prepare, chats, tally.

Secrets: env-file values are never printed. Tool stderr is written only after every env-file value (and the
derived origin / path / models path) is replaced by ``<redacted>``; at the end every file of the output directory
is scanned for the key and the URL parts and only the hit counts are written (``secret_scan.json``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
HOME = Path.home()
KEY_ENV = "ECHOBRIDGE_LLM_API_KEY"  # the deployment variable (config.cpp LLM_API_KEY with the ECHOBRIDGE_ prefix)
SMI = "/mnt/c/Windows/System32/nvidia-smi.exe"
OUTSIDE_ERRORS = ("stall", "timeout", "connect", "connection", "read", "write", "ssl", "unreachable", "resolve")


# ---- env file and secret hygiene ----------------------------------------------------------------------

def read_env_file(path: Path) -> dict[str, str]:
    """tests/blackbox/harness.py read_env_file / phase9_gateway.sh load_env: KEY = text before the first '=',
    value = the rest, stripped, one pair of matching quotes removed.  Never printed."""
    env: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        env[key.strip()] = value
    return env


class Secrets:
    def __init__(self, env_values: dict[str, str]):
        self.values: list[str] = sorted({v for v in env_values.values() if len(v) >= 6}, key=len, reverse=True)
        self.key = env_values.get(KEY_ENV, "")
        self.url_parts: list[str] = []
        url = env_values.get("ECHOBRIDGE_LLM_URL", "")
        if url:
            self.url_parts.append(url)
            parts = urllib.parse.urlsplit(url)
            origin = f"{parts.scheme}://{parts.netloc}"
            if len(origin) >= 6 and origin not in self.url_parts:
                self.url_parts.append(origin)
            if len(parts.path) >= 6:
                self.values.append(parts.path)
        self.values = sorted(set(self.values) | set(self.url_parts), key=len, reverse=True)

    def add_url_parts(self, *parts: str) -> None:
        for p in parts:
            if p and len(p) >= 6 and p not in self.url_parts:
                self.url_parts.append(p)
        self.values = sorted(set(self.values) | set(self.url_parts), key=len, reverse=True)

    def add_redact_only(self, *parts: str) -> None:
        extra = {p for p in parts if p and len(p) >= 6}
        self.values = sorted(set(self.values) | extra, key=len, reverse=True)

    def redact(self, text: str) -> str:
        for v in self.values:
            if v in text:
                text = text.replace(v, "<redacted>")
        return text

    def scan(self, out: Path) -> dict[str, Any]:
        files = key_hits = url_hits = 0
        key_b = self.key.encode() if self.key else b""
        url_b = [p.encode() for p in self.url_parts]
        hit_files: list[str] = []
        for f in sorted(out.rglob("*")):
            if not f.is_file():
                continue
            files += 1
            data = f.read_bytes()
            k = data.count(key_b) if key_b else 0
            u = sum(data.count(p) for p in url_b)
            key_hits += k
            url_hits += u
            if k or u:
                hit_files.append(str(f.relative_to(out)))
        return {"files": files, "key_hits": key_hits, "url_part_hits": url_hits, "files_with_hits": hit_files,
                "key_checked": bool(key_b), "url_parts_checked": len(url_b)}


def base_env(libs: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("ECHOBRIDGE_")}
    env["LD_LIBRARY_PATH"] = str(libs)
    return env


# ---- small helpers -----------------------------------------------------------------------------------

def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def smi() -> str:
    try:
        r = subprocess.run([SMI, "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu,pstate",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        return r.stdout.strip().replace("\r", "")
    except Exception as e:  # noqa: BLE001
        return f"nvidia-smi.exe failed: {type(e).__name__}"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def nearest_rank(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = max(1, math.ceil(p / 100.0 * len(s)))
    return s[k - 1]


def dist(values: list[float]) -> dict[str, Any]:
    v = [float(x) for x in values if x is not None]
    if not v:
        return {"n": 0}
    return {"n": len(v), "min": round(min(v), 1), "p50": round(nearest_rank(v, 50), 1),
            "median": round(statistics.median(v), 1), "p90": round(nearest_rank(v, 90), 1),
            "p95": round(nearest_rank(v, 95), 1), "max": round(max(v), 1), "mean": round(statistics.fmean(v), 1)}


class Ctx:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.tool = Path(os.path.expanduser(a.tool))
        self.gguf = Path(os.path.expanduser(a.gguf))
        self.heldout = (ROOT / a.heldout).resolve() if not os.path.isabs(a.heldout) else Path(a.heldout)
        self.out = (ROOT / a.out).resolve() if not os.path.isabs(a.out) else Path(a.out)
        self.libs = Path(os.path.expanduser(a.libs))
        self.lock = Path(os.path.expanduser(a.lock))
        self.env_file = Path(os.path.expanduser(a.env_file))
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "eval").mkdir(exist_ok=True)
        (self.out / "chats").mkdir(exist_ok=True)
        self.env_values = read_env_file(self.env_file)
        self.secrets = Secrets(self.env_values)
        self.settings: dict[str, Any] | None = None  # in memory only (origin / path)
        self.log_path = self.out / "run_log.jsonl"

    def log(self, **kv: Any) -> None:
        kv = {"t": now_iso(), **kv}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(kv, ensure_ascii=False) + "\n")
        print(self.secrets.redact(json.dumps(kv, ensure_ascii=False)), flush=True)

    def run(self, args: list[str], env: dict[str, str], *, gpu: bool = False, timeout: float = 600,
            stdout_path: Path | None = None, stderr_path: Path | None = None) -> subprocess.CompletedProcess:
        cmd = (["flock", str(self.lock)] if gpu else []) + [str(self.tool)] + args
        try:
            r = subprocess.run(cmd, env=env, capture_output=True, timeout=timeout, cwd=str(ROOT))
        except subprocess.TimeoutExpired as e:
            # the command line holds the origin and path: never let it reach a traceback
            if stderr_path is not None and e.stderr:
                stderr_path.write_text(self.secrets.redact(e.stderr.decode("utf-8", "replace")), encoding="utf-8")
            if stdout_path is not None and e.stdout:
                stdout_path.write_bytes(e.stdout)
            r = subprocess.CompletedProcess(cmd, 124, e.stdout or b"", e.stderr or b"")
            return r
        except OSError as e:
            raise SystemExit(f"cannot run the tool: {type(e).__name__}") from None
        if stdout_path is not None and (r.stdout or not args or args[0] != "--preempt-eval"):
            stdout_path.write_bytes(r.stdout)  # --preempt-eval writes its summary into --out and stderr only
        if stderr_path is not None:
            stderr_path.write_text(self.secrets.redact(r.stderr.decode("utf-8", "replace")), encoding="utf-8")
        return r


# ---- stage 0: the deployment Settings ---------------------------------------------------------------

SETTING_KEYS = ("llm_model", "llm_thinking", "llm_max_tokens", "llm_temperature", "llm_first_token_timeout_s",
                "llm_total_timeout_s", "llm_prewarm")


def load_settings(c: Ctx) -> dict[str, Any]:
    env = base_env(c.libs)
    env.update(c.env_values)
    r = c.run(["--voices-check", "config"], env, timeout=60)
    if r.returncode != 0:
        msg = c.secrets.redact(r.stderr.decode("utf-8", "replace"))[-400:]
        raise SystemExit(f"--voices-check config failed rc={r.returncode}: {msg}")
    j = json.loads(r.stdout.decode("utf-8"))
    s = j["settings"]
    c.settings = {k: s[k] for k in SETTING_KEYS}
    c.settings["_origin"] = s["llm_origin"]
    c.settings["_path"] = s["llm_path"]
    c.settings["_models_path"] = s["llm_models_path"]
    c.secrets.add_url_parts(s["llm_origin"], s["llm_url"])
    c.secrets.add_redact_only(s["llm_path"], s["llm_models_path"])
    del j, s, r  # the URL and the masked key field are not kept
    public = {k: c.settings[k] for k in SETTING_KEYS}
    public["url_from_settings"] = bool(c.settings["_origin"]) and bool(c.settings["_path"])
    public["models_path_from_settings"] = bool(c.settings["_models_path"])
    public["key_env"] = KEY_ENV
    public["key_present"] = bool(c.env_values.get(KEY_ENV, "").strip())
    public["source"] = "echobridge-gateway-tool --voices-check config under the deployment env file (KEY=rest parser)"
    write_json(c.out / "settings.json", public)
    return public


# ---- stage prepare --------------------------------------------------------------------------------

def make_tools_openai() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sys.path.insert(0, str(ROOT / "scripts"))
    import bench_gateway  # noqa: E402  (the bench's own tool list)

    volc = bench_gateway.make_tools()
    openai: list[dict[str, Any]] = []
    for item in volc:
        fn = {"name": item["name"].strip(), "description": item.get("description", "")}
        params = item.get("parameters")
        fn["parameters"] = params if isinstance(params, dict) else {"type": "object", "properties": {}}
        openai.append({"type": "function", "function": fn})
    return volc, openai


def stage_prepare(c: Ctx) -> None:
    a = c.a
    cond: dict[str, Any] = {"date": now_iso(), "tool": str(c.tool), "tool_sha1": sha1(c.tool),
                            "gguf": str(c.gguf), "gguf_sha256": sha256(c.gguf),
                            "heldout": str(c.heldout.relative_to(ROOT)), "heldout_sha256": sha256(c.heldout),
                            "libs": str(c.libs), "n": a.n, "seed": a.seed}
    settings = load_settings(c)
    c.log(stage="config", settings=settings)

    env = base_env(c.libs)
    ev = c.out / "eval"
    # 1. whole held-out corpus: which lines have an accepted P
    cond["smi_before_eval_all"] = smi()
    emit_all = ev / "emit_all"
    if emit_all.exists():
        shutil.rmtree(emit_all)
    r = c.run(["--preempt-eval", str(c.heldout), "--gguf", str(c.gguf), "--top-k", "0",
               "--out", str(ev / "heldout_all.jsonl"), "--emit-messages", str(emit_all)],
              env, gpu=True, stdout_path=ev / "heldout_all.summary.json", stderr_path=ev / "heldout_all.stderr.log")
    cond["eval_all_rc"] = r.returncode
    cond["smi_after_eval_all"] = smi()
    if r.returncode != 0:
        write_json(c.out / "conditions.json", cond)
        raise SystemExit(f"--preempt-eval on the held-out corpus failed rc={r.returncode}")

    heldout = read_jsonl(c.heldout)
    manifest_all = {m["id"]: m for m in read_jsonl(emit_all / "manifest.jsonl")}
    # 2. stratified selection over accepted lines
    counts: dict[str, int] = {}
    for h in heldout:
        counts[h["category"]] = counts.get(h["category"], 0) + 1
    total = sum(counts.values())
    quota = {k: a.n * v / total for k, v in counts.items()}
    alloc = {k: int(math.floor(q)) for k, q in quota.items()}
    left = a.n - sum(alloc.values())
    order = sorted(counts, key=lambda k: (-(quota[k] - alloc[k]), list(counts).index(k)))
    for k in order[:left]:
        alloc[k] += 1
    rng = random.Random(a.seed)
    chosen: set[str] = set()
    eligible_by_cat: dict[str, int] = {}
    for cat in counts:
        elig = [h["id"] for h in heldout if h["category"] == cat and h["id"] in manifest_all]
        eligible_by_cat[cat] = len(elig)
        if len(elig) < alloc[cat]:
            raise SystemExit(f"category {cat}: {len(elig)} accepted lines < allocation {alloc[cat]}")
        chosen.update(rng.sample(elig, alloc[cat]))
    subset = [h for h in heldout if h["id"] in chosen]
    write_jsonl(c.out / "subset.jsonl", subset)
    write_json(c.out / "selection.json", {
        "rule": "largest-remainder allocation of N over the held-out category counts; random.Random(seed).sample "
                "of each category's accepted lines (held-out order); output in held-out order",
        "n": a.n, "seed": a.seed, "category_counts": counts, "allocation": alloc,
        "eligible_accepted": eligible_by_cat, "accepted_total": len(manifest_all),
        "ids": [h["id"] for h in subset]})
    c.log(stage="select", n=len(subset), allocation=alloc)

    # 3. the subset's exact hop-0 messages
    msgs = c.out / "messages"
    if msgs.exists():
        shutil.rmtree(msgs)
    cond["smi_before_eval_subset"] = smi()
    r = c.run(["--preempt-eval", str(c.out / "subset.jsonl"), "--gguf", str(c.gguf), "--top-k", "0",
               "--out", str(ev / "subset.jsonl"), "--emit-messages", str(msgs)],
              env, gpu=True, stdout_path=ev / "subset.summary.json", stderr_path=ev / "subset.stderr.log")
    cond["eval_subset_rc"] = r.returncode
    cond["smi_after_eval_subset"] = smi()
    if r.returncode != 0:
        write_json(c.out / "conditions.json", cond)
        raise SystemExit(f"--preempt-eval on the subset failed rc={r.returncode}")
    sub_manifest = {m["id"]: m for m in read_jsonl(msgs / "manifest.jsonl")}
    checks = {"subset_lines": len(subset), "subset_accepted": len(sub_manifest), "phrase_mismatch": [],
              "messages_mismatch": []}
    for h in subset:
        m = sub_manifest.get(h["id"])
        if m is None:
            checks["phrase_mismatch"].append(h["id"])
            continue
        if m["phrase"] != manifest_all[h["id"]]["phrase"]:
            checks["phrase_mismatch"].append(h["id"])
        if (msgs / m["messages"]).read_bytes() != (emit_all / manifest_all[h["id"]]["messages"]).read_bytes():
            checks["messages_mismatch"].append(h["id"])

    # 4. tools.json, checked against the C++ convert_tools
    volc, openai = make_tools_openai()
    write_json(c.out / "tools.json", openai)
    names = sorted(t["function"]["name"] for t in openai)
    case_file = c.out / "tools_selftest.json"
    write_json(case_file, {"groups": {"convert_tools": [
        {"id": "bench_make_tools", "in": volc, "want": {"tools": openai, "names": names}}]}})
    r = c.run(["--selftest", str(case_file)], env, timeout=60,
              stdout_path=c.out / "tools_selftest.out.json", stderr_path=c.out / "tools_selftest.stderr.log")
    st = json.loads(r.stdout.decode("utf-8").strip().splitlines()[-1])
    checks["tools_selftest"] = {"rc": r.returncode, "cases": st.get("cases"), "mismatches": st.get("mismatches")}
    cond["checks"] = checks
    write_json(c.out / "conditions.json", cond)
    c.log(stage="prepare_checks", checks=checks)
    bad = (checks["subset_accepted"] != len(subset) or checks["phrase_mismatch"] or checks["messages_mismatch"]
           or r.returncode != 0 or st.get("mismatches") != 0 or st.get("cases") != 1)
    if bad:
        raise SystemExit("prepare checks failed (see conditions.json)")


# ---- stage chats / resend -------------------------------------------------------------------------

def chat_result(path: Path) -> dict[str, Any]:
    """The terminal item and the stats of stream chat1 in a --llm-check chat capture (tally only)."""
    res: dict[str, Any] = {"end_type": "none", "error": None, "stats": None, "warm_stats": None}
    if not path.exists():
        res["end_type"] = "missing"
        return res
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        stream = j.get("stream")
        if stream == "warm" and "stats" in j:
            res["warm_stats"] = j["stats"]
        if stream != "chat1":
            continue
        if "stats" in j:
            res["stats"] = j["stats"]
        elif j.get("type") in ("end", "tool_calls", "failed", "timeout") and res["end_type"] == "none":
            res["end_type"] = j["type"]
            res["error"] = j.get("error")
    return res


def outside_failure(res: dict[str, Any]) -> str | None:
    """An outside reason (provider load or network), or None.  429 first, as the task names it."""
    if res["end_type"] not in ("failed", "timeout", "none", "missing"):
        return None
    st = res["stats"] or {}
    status = st.get("http_status") or 0
    err = (res["error"] or st.get("error") or "").lower()
    if status == 429 or "429" in err:
        return "http_429"
    if status >= 500 or any(f"http {x}" in err for x in range(500, 600)):
        return f"http_{status or '5xx'}"
    if st.get("stalled"):
        return "stall"
    if res["end_type"] in ("timeout", "none", "missing"):
        return res["end_type"]
    if any(w in err for w in OUTSIDE_ERRORS):
        return "transport"
    return None


def chat_args(c: Ctx, msg_file: Path) -> list[str]:
    s = c.settings
    assert s is not None
    args = ["--llm-check", "chat", "--origin", s["_origin"], "--path", s["_path"],
            "--models-path", s["_models_path"], "--model", str(s["llm_model"]), "--thinking", str(s["llm_thinking"]),
            "--max-tokens", str(int(s["llm_max_tokens"])), "--temperature", repr(float(s["llm_temperature"])),
            "--ft", repr(float(s["llm_first_token_timeout_s"])), "--total", repr(float(s["llm_total_timeout_s"])),
            "--prewarm", "1" if s["llm_prewarm"] else "0", "--key-env", KEY_ENV,
            "--messages", str(msg_file), "--tools", str(c.out / "tools.json"), "--tool-choice", "auto"]
    if s["llm_prewarm"]:
        args.append("--warm-first")  # the session's warm at session.create (session.cpp start_warm_locked)
    return args


def send_one(c: Ctx, line_id: str, try_no: int) -> dict[str, Any]:
    env = base_env(c.libs)
    env[KEY_ENV] = c.env_values[KEY_ENV]
    chats = c.out / "chats"
    msg = c.out / "messages" / f"{line_id}.messages.json"
    out = chats / f"{line_id}.chat.jsonl"
    t0 = time.monotonic()
    started = now_iso()
    r = c.run(chat_args(c, msg), env, timeout=180, stdout_path=out, stderr_path=chats / f"{line_id}.stderr.log")
    wall_ms = (time.monotonic() - t0) * 1000
    res = chat_result(out)
    st = res["stats"] or {}
    rec = {"id": line_id, "try": try_no, "started": started, "wall_ms": round(wall_ms, 1), "rc": r.returncode,
           "end_type": res["end_type"], "http_status": st.get("http_status"), "attempts": st.get("attempts"),
           "stalled": st.get("stalled"), "first_content_ms": st.get("first_content_ms"),
           "reused_socket": st.get("reused_socket"), "error": c.secrets.redact(str(res["error"] or st.get("error") or "")),
           "outside_failure": outside_failure(res)}
    with (chats / "requests.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def tries_of(c: Ctx, line_id: str) -> int:
    reqs = c.out / "chats" / "requests.jsonl"
    if not reqs.exists():
        return 0
    return sum(1 for r in read_jsonl(reqs) if r["id"] == line_id)


def stage_chats(c: Ctx, resend: bool) -> None:
    if c.settings is None:
        load_settings(c)
    ids = json.loads((c.out / "selection.json").read_text(encoding="utf-8"))["ids"]
    if c.a.only:
        ids = [i for i in ids if i in set(c.a.only)]
    chats = c.out / "chats"
    sent = 0
    for line_id in ids:
        out = chats / f"{line_id}.chat.jsonl"
        n_tries = tries_of(c, line_id)
        if resend:
            if not out.exists():
                continue
            why = outside_failure(chat_result(out))
            if why is None:
                continue
            out.rename(chats / f"{line_id}.try{n_tries}.chat.jsonl")
            err = chats / f"{line_id}.stderr.log"
            if err.exists():
                err.rename(chats / f"{line_id}.try{n_tries}.stderr.log")
            c.log(stage="resend", id=line_id, previous_try=n_tries, reason=why)
        elif out.exists():
            continue  # resume: this line already has a result
        if sent:
            time.sleep(c.a.gap_s)
        rec = send_one(c, line_id, n_tries + 1)
        sent += 1
        c.log(stage="chat", **{k: rec[k] for k in ("id", "try", "rc", "end_type", "http_status", "attempts",
                                                    "stalled", "first_content_ms", "reused_socket",
                                                    "outside_failure", "wall_ms")})
    pending = []
    for line_id in ids:
        why = outside_failure(chat_result(chats / f"{line_id}.chat.jsonl"))
        if why:
            pending.append({"id": line_id, "reason": why})
    c.log(stage="chats_done", sent=sent, outside_failures=pending)


# ---- stage tally ----------------------------------------------------------------------------------

def stage_tally(c: Ctx) -> int:
    env = base_env(c.libs)
    heldout = {h["id"]: h for h in read_jsonl(c.heldout)}
    ids = json.loads((c.out / "selection.json").read_text(encoding="utf-8"))["ids"]
    manifest = {m["id"]: m for m in read_jsonl(c.out / "messages" / "manifest.jsonl")}
    chats = c.out / "chats"
    rows = [{"id": i, "phrase": manifest[i]["phrase"], "in": str(chats / f"{i}.chat.jsonl")} for i in ids]
    write_jsonl(c.out / "dedup_manifest.jsonl", rows)
    r = c.run(["--dedup-replay", "--manifest", str(c.out / "dedup_manifest.jsonl"), "--out",
               str(c.out / "dedup.jsonl")], env, timeout=120,
              stdout_path=c.out / "dedup_summary.json", stderr_path=c.out / "dedup.stderr.log")
    dedup_rc = r.returncode
    dd = {d["id"]: d for d in read_jsonl(c.out / "dedup.jsonl") if d.get("id")}
    reqs = read_jsonl(chats / "requests.jsonl") if (chats / "requests.jsonl").exists() else []
    items = []
    for i in ids:
        d = dd[i]
        res = chat_result(chats / f"{i}.chat.jsonl")
        st = res["stats"] or {}
        ws = res["warm_stats"] or {}
        ft = d.get("first_text_t_ms")
        fr = d.get("first_release_t_ms")
        fc = d.get("first_content_ms")
        hold = (fr - ft) if (fr is not None and ft is not None) else None
        clean = (d.get("attempts") == 1 and d.get("stalled") is False and d.get("end_type") in ("end", "tool_calls"))
        items.append({
            "id": i, "category": heldout[i]["category"], "utterance": heldout[i]["text"], "phrase": d["phrase"],
            "outcome": d["outcome"], "released": d["released"], "text_done": d["text_done"],
            "doubled": d["doubled"], "miss_lcp": d["miss_lcp"], "miss_contains": d["miss_contains"],
            "end_type": d["end_type"], "attempts": d.get("attempts"), "stalled": d.get("stalled"),
            "http_status": d.get("http_status"), "first_content_ms": fc, "headers_ms": st.get("headers_ms"),
            "reused_socket": st.get("reused_socket"), "warm_headers_ms": ws.get("headers_ms"),
            "warm_http_status": ws.get("http_status"), "first_text_t_ms": ft, "first_release_t_ms": fr,
            "hold_ms": round(hold, 1) if hold is not None else None,
            "release_after_write_ms": round(fc + hold, 1) if (fc is not None and hold is not None) else None,
            "released_chars": len(d["released"]), "clean": clean,
            "tries": sum(1 for q in reqs if q["id"] == i), "error": d.get("error"),
        })
    completed = [x for x in items if x["end_type"] in ("end", "tool_calls")]
    clean = [x for x in items if x["clean"]]
    outcomes: dict[str, int] = {}
    ends: dict[str, int] = {}
    by_phrase: dict[str, int] = {}
    for x in items:
        outcomes[x["outcome"]] = outcomes.get(x["outcome"], 0) + 1
        ends[x["end_type"]] = ends.get(x["end_type"], 0) + 1
        by_phrase[x["phrase"]] = by_phrase.get(x["phrase"], 0) + 1
    hit = outcomes.get("hit", 0)
    short = outcomes.get("short_drop", 0)
    miss = outcomes.get("miss", 0)
    summary = {
        "date": now_iso(), "n": len(items), "completed": len(completed), "clean": len(clean),
        "dedup_replay_rc": dedup_rc, "doubled": sum(1 for x in items if x["doubled"]),
        "outcomes": outcomes, "end_types": ends, "phrases": by_phrase,
        "dedup_rate": round((hit + short) / (hit + short + miss), 4) if (hit + short + miss) else None,
        "requests_sent": len(reqs), "tries_per_line_max": max((x["tries"] for x in items), default=0),
        "http_429_attempts_seen": sum(1 for q in reqs if q.get("http_status") == 429 or q.get("outside_failure") == "http_429"),
        "ttft_first_content_ms": {"clean": dist([x["first_content_ms"] for x in clean]),
                                  "completed": dist([x["first_content_ms"] for x in completed])},
        "headers_ms_clean": dist([x["headers_ms"] for x in clean]),
        "warm_headers_ms": dist([x["warm_headers_ms"] for x in items if x["warm_headers_ms"]]),
        "release_after_write_ms_clean": dist([x["release_after_write_ms"] for x in clean]),
        "hold_ms_clean": dist([x["hold_ms"] for x in clean]),
        "reused_socket_true": sum(1 for x in items if x["reused_socket"]),
        "ttft_by_phrase_clean": {p: dist([x["first_content_ms"] for x in clean if x["phrase"] == p]) for p in by_phrase},
    }
    settings = json.loads((c.out / "settings.json").read_text(encoding="utf-8"))
    conditions = json.loads((c.out / "conditions.json").read_text(encoding="utf-8"))
    write_json(c.out / "p4_continuation.json", {"settings": settings, "conditions": conditions, "summary": summary,
                                                "items": items})
    # the review table: every continuation in full
    lines = ["# Step 4b continuations (every line; S = P + released = text_done)", "",
             "| # | id | category | utterance | P | released | outcome | end | att | ttft ms |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for n, x in enumerate(items, 1):
        rel = (x["released"] or "").replace("|", "\\|").replace("\n", "⏎")
        utt = x["utterance"].replace("|", "\\|")
        lines.append(f"| {n} | {x['id']} | {x['category']} | {utt} | {x['phrase']} | {rel} | {x['outcome']} | "
                     f"{x['end_type']} | {x['attempts']} | {x['first_content_ms']} |")
    (c.out / "continuations.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    scan = c.secrets.scan(c.out)
    write_json(c.out / "secret_scan.json", scan)
    c.log(stage="tally", n=len(items), completed=len(completed), clean=len(clean), doubled=summary["doubled"],
          outcomes=outcomes, end_types=ends, dedup_rc=dedup_rc, ttft_clean=summary["ttft_first_content_ms"]["clean"],
          secret_key_hits=scan["key_hits"], secret_url_hits=scan["url_part_hits"])
    return 0 if (dedup_rc == 0 and summary["doubled"] == 0) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prepare", "chats", "resend", "tally", "all"])
    ap.add_argument("--tool", default=str(HOME / "build/echobridge/echobridge-gateway-tool"))
    ap.add_argument("--gguf", default=str(HOME / "models/echobridge/qwen3-0.6b-q4_k_m.gguf"))
    ap.add_argument("--heldout", default="var/bench/phase9/p4_quality/heldout.jsonl")
    ap.add_argument("--out", default="var/bench/phase9/p4_continuation")
    ap.add_argument("--env-file", default=str(HOME / ".config/echobridge/echobridge.env"))
    ap.add_argument("--libs", default=str(HOME / "build/fork-snap/bin"))
    ap.add_argument("--lock", default=str(HOME / "work/p3/gpu.lock"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--gap-s", type=float, default=2.0, help="pause between two chat requests")
    ap.add_argument("--only", nargs="*", help="chats/resend: restrict to these ids")
    a = ap.parse_args()
    c = Ctx(a)
    if KEY_ENV not in c.env_values or not c.env_values[KEY_ENV].strip():
        print(f"{KEY_ENV} is not set in the env file", file=sys.stderr)
        return 2
    if a.stage in ("prepare", "all"):
        stage_prepare(c)
    if a.stage in ("chats", "all"):
        stage_chats(c, resend=False)
    if a.stage == "resend":
        stage_chats(c, resend=True)
    if a.stage in ("tally", "all"):
        return stage_tally(c)
    return 0


if __name__ == "__main__":
    sys.exit(main())
