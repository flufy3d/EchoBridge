#!/usr/bin/env python3
"""PHASE9 Phase 4 hand-off sweep (phase4_plan.md §11 step 6, phase4_interfaces.md §8.7, owner step 6c).

  python scripts/p4_handoff_sweep.py --wav FIXTURE.wav --out var/bench/phase9/p4_session/handoff_sweep.json
          [--repeats 3] [--offsets -400:100:50] [--first-cps 1,4] [--pauses-ms 0,300,600]
  python scripts/p4_handoff_sweep.py --reanalyze SWEEP.json --server-log SWEEP.server.log --out OUT.json
  python scripts/p4_handoff_sweep.py --wav FIXTURE.wav --dry-run

Built on tests/blackbox/harness.py only (Gateway with {ECHOBRIDGE_PREEMPT: "1"}, FakeLLM.respond(fn) with
Reply.first_delay_s and Reply.chunks, the Ws session client, the gateway log); no new client.  The bench's
classifier and join (scripts/bench_gateway.py) are imported, not copied.

Per turn the FakeLLM reads P from the hop-0 request's continuation note (the test_preempt oracle), holds the
response headers back for est_audio_s(P) + offset after the request arrived, and answers with a reply that
never starts with core(P), so the dedup misses and releases the first delta at once.  The first delta has
1 or 4 code points, then a pause of 0/300/600 ms, then the rest.  Grid 11 offsets x 2 x 3 x 3 = 198 turns.

Every summary bins by the MEASURED offset = release_ms - the playback end of P's last frame (frame
chunk_frames[0] - 1, from the client's frame arrivals), never by the intended one.  Recorded per turn: the
measured offset, the junction gap, text order = audio order, and the server class against the bench class for
every frame hole (>= 300 ms).  A class disagreement is a defect.

GPU: the gateway loads every model.  The script holds ~/work/p3/gpu.lock itself (or checks an inherited
GPU_LOCK_FD, or trusts --lock-held when started under `flock`), reads nvidia-smi.exe before and after, and
refuses on a busy GPU.  It never starts the Python gateway: ECHOBRIDGE_BB_CMD is the C++ server.  The env file
is read by the harness (values never printed).  The output holds P (a local evaluation artefact, contract §3);
no transcript or reply text other than the scripted reply's length.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import bench_gateway as B  # noqa: E402  (the classifier and the join, imported: contract §8.7)

NOTE_RE = re.compile(r"（你已经说出了「(.*)」，请从这句话后面直接接着说，不要重复。）$", re.S)
REPLIES = (  # never start with core(P): the first code point differs from N(P)'s first (pick_reply)
    "关于这件事情，我建议先看看具体情况。",
    "其实这件事情，我建议先看看具体情况。",
)
SMI = "/mnt/c/Windows/System32/nvidia-smi.exe"
IDLE_MAX_MIB = 1200


def est_audio_s(phrase: str) -> float:
    """Plan §8.6: the §1 duration fit + 2 x its residual sd (0.21 s) + a first-frame bound."""
    return 0.51 + 0.199 * len(phrase) + 0.42 + 0.2


def oracle_phrase(last_user_text: str) -> str:
    m = NOTE_RE.search(last_user_text)
    return m.group(1) if m else ""


def pick_reply(phrase: str) -> str:
    folded = B.alnum_fold(phrase)
    for reply in REPLIES:
        if not folded or B.alnum_fold(reply)[:1] != folded[:1]:
            return reply
    return REPLIES[0]


def reply_chunks(reply: str, first_cps: int, pause_s: float) -> list[Any]:
    """[(first delta, pause after it)] + the rest in 2-code-point chunks (FakeLLM default chunk delay)."""
    rest = reply[first_cps:]
    return [(reply[:first_cps], pause_s)] + [rest[i : i + 2] for i in range(0, len(rest), 2)]


def parse_range(spec: str) -> list[int]:
    lo, hi, step = (int(x) for x in spec.split(":"))
    return list(range(lo, hi + 1, step))


def make_grid(args: argparse.Namespace) -> list[dict[str, Any]]:
    offsets = parse_range(args.offsets)
    cps = [int(x) for x in args.first_cps.split(",") if x]
    pauses = [int(x) for x in args.pauses_ms.split(",") if x]
    cells: list[dict[str, Any]] = []
    for rep in range(args.repeats):
        block = [
            {"repeat": rep + 1, "offset_ms": o, "first_cps": c, "pause_ms": p}
            for o in offsets
            for c in cps
            for p in pauses
        ]
        if args.shuffle_seed:
            random.Random(args.shuffle_seed * 1000 + rep).shuffle(block)
        cells.extend(block)
    return cells


# ---------------------------------------------------------------------------
# Analysis (pure; used live and by --reanalyze and the unit tests)
# ---------------------------------------------------------------------------


def match_holes(client: list[dict[str, Any]], server: list[dict[str, Any]]) -> dict[str, Any]:
    """Pair client frame holes (>= 300 ms; the padded-tail frame excluded, F33) with server holes by frame
    index (exact, else +-1).  A pair whose classes differ is a disagreement (a defect)."""
    pairs, disagreements = [], []
    server_left = list(server)
    unmatched_client = []
    for hole in (h for h in client if not h.get("padded_tail")):
        match = next((s for s in server_left if s["frame"] == hole["frame"]), None)
        if match is None:
            match = next((s for s in server_left if abs(s["frame"] - hole["frame"]) == 1), None)
        if match is None:
            unmatched_client.append(hole)
            continue
        server_left.remove(match)
        pair = {
            "frame": hole["frame"], "server_frame": match["frame"], "bench_class": hole["class"],
            "server_class": match["class"], "bench_len_ms": hole["len_ms"], "server_len_ms": match["len_ms"],
        }
        pairs.append(pair)
        if hole["class"] != match["class"]:
            disagreements.append(pair)

    def edge(h: dict[str, Any]) -> bool:
        return abs(h["len_ms"] - B.DEAD_AIR_MS) <= 25.0

    return {
        "pairs": pairs,
        "disagreements": disagreements,
        "unmatched_client": [dict(h, near_threshold=edge(h)) for h in unmatched_client],
        "unmatched_server": [dict(h, near_threshold=edge(h)) for h in server_left],
    }


def analyze_turn(turn: dict[str, Any], slog: B.ServerLog) -> dict[str, Any]:
    """Join one sweep turn with the gateway log through bench_gateway.join_turn, then the sweep's fields."""
    out: dict[str, Any] = {}
    if turn.get("error"):
        return out
    joined = B.join_turn(turn, slog, None)
    pre = joined.get("server")
    out["server"] = pre
    out["frame_holes"] = joined.get("frame_holes", [])
    out["server_holes"] = joined.get("server_holes", [])
    out["air_rederived_equal"] = joined.get("air_rederived_equal")
    out["junction_frame"] = joined.get("junction_frame")
    out["junction_gap_ms"] = joined.get("junction_gap_ms")
    out["junction_audible_gap_ms"] = joined.get("junction_audible_gap_ms")
    out["junction_hole"] = joined.get("junction_hole")
    out["cont_audio_after_asr_ms"] = joined.get("cont_audio_after_asr_ms")
    out["frames_match"] = joined.get("frames_match")
    arrivals = turn.get("hop0_frame_arrival_ms") or []
    _, ends = B.playback(arrivals)
    j = joined.get("junction_frame")
    release = B.ms_or_none(pre.get("release_ms")) if pre else None
    p_end = round(ends[j - 1], 1) if j and 1 <= j <= len(ends) else None
    out["p_end_ms"] = p_end
    out["measured_offset_ms"] = round(release - p_end, 1) if release is not None and p_end is not None else None
    req = turn.get("req_after_asr_ms")
    if p_end is not None and req is not None and turn.get("est_audio_s") is not None:
        out["p_end_minus_est_ms"] = round(p_end - (req + turn["est_audio_s"] * 1000.0), 1)
    second = turn.get("second_delta_after_asr_ms")
    cont_arrival = arrivals[j] if j is not None and j < len(arrivals) else None
    checks = {
        "first_delta_is_p": turn.get("first_delta_is_p"),
        "text_done_is_p_plus_reply": turn.get("text_done_ok"),
        "cont_text_before_cont_audio": (second <= cont_arrival) if second is not None and cont_arrival is not None else None,
        "dedup_miss": (pre.get("dedup") == "miss") if pre and pre.get("outcome") == "spoken" else None,
    }
    out["order_checks"] = checks
    out["order_ok"] = all(v is not False for v in checks.values())
    out["holes_match"] = match_holes(out["frame_holes"], out["server_holes"])
    return out


def bin_of(value: float | None, width: float) -> str | None:
    if value is None:
        return None
    lo = int((value // width) * width)
    return f"[{lo},{lo + int(width)})"


def summarize(turns: list[dict[str, Any]], bin_ms: float) -> dict[str, Any]:
    ok = [t for t in turns if not t.get("error")]
    joined = [t for t in ok if t.get("server")]
    spoken = [t for t in joined if t["server"].get("outcome") == "spoken"]
    disagreements = [
        {"index": t.get("index"), **d} for t in joined for d in (t.get("holes_match") or {}).get("disagreements", [])
    ]
    bins: dict[str, dict[str, Any]] = {}
    for t in spoken:
        key = bin_of(t.get("measured_offset_ms"), bin_ms)
        if key is None:
            continue
        b = bins.setdefault(key, {"n": 0, "gaps": [], "junction_holes": 0, "holes_300": 0, "bench_classes": Counter(), "disagreements": 0})
        b["n"] += 1
        b["gaps"].append(t.get("junction_gap_ms"))
        b["junction_holes"] += 1 if t.get("junction_hole") else 0
        holes = [h for h in t.get("frame_holes") or [] if not h.get("padded_tail")]
        b["holes_300"] += len(holes)
        b["bench_classes"].update(h["class"] for h in holes)
        b["disagreements"] += len((t.get("holes_match") or {}).get("disagreements", []))
    bins_out = {}
    for key in sorted(bins, key=lambda k: int(k[1:].split(",")[0])):
        b = bins[key]
        bins_out[key] = {
            "n": b["n"], "junction_gap_ms": B.stats4(b["gaps"]), "junction_holes_gt20ms": b["junction_holes"],
            "holes_ge300ms": b["holes_300"], "bench_classes": dict(b["bench_classes"]), "disagreements": b["disagreements"],
        }
    return {
        "turns": len(turns),
        "turns_ok": len(ok),
        "turns_failed": [t.get("index") for t in turns if t.get("error")],
        "turns_without_preempt_line": [t.get("index") for t in ok if not t.get("server")],
        "outcome": dict(Counter(t["server"].get("outcome") for t in joined)),
        "dedup": dict(Counter(t["server"].get("dedup") for t in spoken)),
        "phrase_chars": dict(Counter(t.get("phrase_chars") for t in ok)),
        "measured_offset_ms": B.stats4([t.get("measured_offset_ms") for t in spoken]),
        "junction_gap_ms": B.stats4([t.get("junction_gap_ms") for t in spoken]),
        "p_end_minus_est_ms": B.stats4([t.get("p_end_minus_est_ms") for t in spoken]),
        "bins_by_measured_offset": bins_out,
        "hole_pairs": sum(len((t.get("holes_match") or {}).get("pairs", [])) for t in joined),
        "class_disagreements": disagreements,
        "unmatched_holes": [
            {"index": t.get("index"), "side": side, **h}
            for t in joined
            for side in ("unmatched_client", "unmatched_server")
            for h in (t.get("holes_match") or {}).get(side, [])
        ],
        "air_rederived_mismatch": [t.get("index") for t in joined if t.get("air_rederived_equal") is False],
        "order_failures": [
            {"index": t.get("index"), "checks": t.get("order_checks")} for t in ok if t.get("order_ok") is False
        ],
        "frames_differ": [t.get("index") for t in joined if t.get("frames_match") is False],
        "defect": bool(disagreements),
        # no spoken turn joined to a `preempt` line: the sweep measured nothing (exit 4, never a pass)
        "no_data": not spoken,
    }


def exit_code(summary: dict[str, Any]) -> int:
    """1: a class disagreement (a defect); 4: no spoken turn with a preempt line (nothing measured); else 0."""
    if summary["defect"]:
        return 1
    if summary["no_data"]:
        print("no spoken turn joined to a preempt line: the sweep measured nothing (exit 4)", file=sys.stderr)
        return 4
    return 0


def analyze_all(turns: list[dict[str, Any]], slog: B.ServerLog, bin_ms: float) -> dict[str, Any]:
    for turn in turns:
        turn.update(analyze_turn(turn, slog))
    return summarize(turns, bin_ms)


# ---------------------------------------------------------------------------
# Live sweep
# ---------------------------------------------------------------------------


def smi() -> str:
    try:
        return subprocess.run(
            [SMI, "--query-gpu=memory.used,memory.total,utilization.gpu,pstate", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"unavailable: {type(exc).__name__}"


def vram_mib() -> int | None:
    try:
        out = subprocess.run(
            [SMI, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20
        ).stdout.strip()
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def hold_gpu_lock(path: str, wait_s: float, lock_held: bool) -> tuple[Any, str]:
    """The GPU rule: hold ~/work/p3/gpu.lock for the whole sweep."""
    import fcntl

    if lock_held:
        return None, "caller holds it (--lock-held)"
    fd_env = os.environ.get("GPU_LOCK_FD", "")
    if fd_env:
        if not fd_env.isdigit() or os.path.realpath(f"/proc/self/fd/{fd_env}") != os.path.realpath(path):
            raise SystemExit(f"GPU_LOCK_FD={fd_env} is not an open fd on {path}: refusing")
        try:
            fcntl.flock(int(fd_env), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"fd {fd_env} does not hold {path}: refusing") from None
        return None, f"outer, inherited fd {fd_env}"
    handle = open(path, "a")
    deadline = time.monotonic() + wait_s
    while True:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return handle, "own"
        except BlockingIOError:
            if time.monotonic() > deadline:
                raise SystemExit(f"GPU lock busy ({path}) for {wait_s:.0f} s: not starting") from None
            time.sleep(1.0)


def scrape(gw: Any) -> dict[str, Any]:
    info = B.scrape_metrics(f"{gw.base_url}/metrics", str(gw.log_path))
    return info


async def one_turn(H: Any, ws: Any, fake: Any, pcm: bytes, cell: dict[str, Any], index: int) -> dict[str, Any]:
    meta: dict[str, Any] = {}

    def fn(req: Any) -> Any:
        phrase = oracle_phrase(req.last_user_text())
        reply = pick_reply(phrase)
        delay = max(0.0, (est_audio_s(phrase) if phrase else 0.0) + cell["offset_ms"] / 1000.0)
        meta.setdefault("requests", []).append({"t": req.t, "phrase": phrase, "first_delay_s": round(delay, 3)})
        meta["reply"] = reply  # the served (last) request's reply
        return H.Reply(text=reply, chunks=reply_chunks(reply, cell["first_cps"], cell["pause_ms"] / 1000.0), first_delay_s=delay)

    fake.respond(fn)
    turn: dict[str, Any] = {"index": index, **cell}
    n0 = ws.index()
    t_speech_end = await ws.say(pcm)
    try:
        ev = await ws.wait_for(
            ("conversation.item.input_audio_transcription.completed", "conversation.item.input_audio_transcription.failed"),
            after=n0, timeout=30,
        )
        if ev.type.endswith(".failed"):
            turn["error"] = "transcription.failed"
            return turn
        ci = next(i for i in range(n0, len(ws.events)) if ws.events[i] is ev)
        await ws.wait_done(after=ci, timeout=60)
    except (TimeoutError, ConnectionError) as exc:
        turn["error"] = f"{type(exc).__name__}: {exc}"
        return turn
    timed = [(e.t, e.data) for e in ws.events[n0:]]
    fields = B.hop0_fields(timed, ev.t, t_speech_end)
    texts = fields.pop("_texts") or {}
    turn.update(fields)
    rid = fields.get("first_response_id")
    deltas = [e for e in ws.events[ci:] if e.data.get("response_id") == rid and e.type == "response.output_text.delta"]
    turn["second_delta_after_asr_ms"] = round((deltas[1].t - ev.t) * 1000.0, 1) if len(deltas) > 1 else None
    reqs = meta.get("requests", [])
    # The request that served the reply is the last one: an aborted speculative request (sent before the ASR
    # final, then re-issued) comes first.  req_after_asr_ms is negative when the served request was speculative.
    served = reqs[-1] if reqs else None
    phrase = served["phrase"] if served else ""
    reply = meta.get("reply", "")
    turn["chat_requests"] = len(reqs)
    turn["phrase"] = phrase
    turn["phrase_chars"] = len(phrase)
    turn["est_audio_s"] = round(est_audio_s(phrase), 3) if phrase else None
    turn["first_delay_s"] = served["first_delay_s"] if served else None
    turn["req_after_asr_ms"] = round((served["t"] - ev.t) * 1000.0, 1) if served else None
    turn["reply_chars"] = len(reply)
    turn["first_delta_is_p"] = (texts.get("first") == phrase) if phrase else None
    turn["text_done_ok"] = (texts.get("done") == phrase + reply) if phrase and texts.get("done") is not None else None
    return turn


async def live(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(ROOT / "tests" / "blackbox"))
    import harness as H  # noqa: E402

    server = os.path.expanduser(args.server)
    if not (os.path.isfile(server) and os.access(server, os.X_OK)):
        print(f"no C++ server binary {server}: refusing (never the Python gateway)", file=sys.stderr)
        return 2
    os.environ["ECHOBRIDGE_BB_CMD"] = server
    os.environ.setdefault("LD_LIBRARY_PATH", os.path.expanduser("~/build/fork-snap/bin"))
    cells = make_grid(args)
    if args.max_turns:
        cells = cells[: args.max_turns]
    lock, lock_mode = hold_gpu_lock(os.path.expanduser(args.gpu_lock), args.lock_wait_s, args.lock_held)
    smi_before = smi()
    v0 = vram_mib()
    if not args.no_idle_check and (v0 is None or v0 > IDLE_MAX_MIB):
        print(f"GPU not idle ({smi_before}): refusing", file=sys.stderr)
        return 3
    pcm = H.load_pcm16k(str(Path(args.wav).resolve()))
    overrides = {"ECHOBRIDGE_PREEMPT": "1"}
    for kv in args.override:
        key, _, value = kv.partition("=")
        overrides[key] = value
    t_start = time.monotonic()
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    fake = H.FakeLLM().start()
    gw = H.Gateway(fake, overrides=overrides)
    turns: list[dict[str, Any]] = []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    readyz: Any = None
    m_start = m_end = None
    try:
        gw.start()
        readyz = gw.get("/readyz").json()
        ws = await H.Ws.connect(gw)
        await ws.session_create()
        m_start = scrape(gw)
        for index, cell in enumerate(cells, 1):
            turn = await one_turn(H, ws, fake, pcm, cell, index)
            turns.append(turn)
            print(
                f"{index:03d}/{len(cells)} off={cell['offset_ms']:+d} cps={cell['first_cps']} pause={cell['pause_ms']} "
                f"P={turn.get('phrase_chars')}cp status={turn.get('hop0_status')} err={turn.get('error')}",
                flush=True,
            )
            await asyncio.sleep(args.pause)
        m_end = scrape(gw)
        await ws.close()
    finally:
        rc = gw.stop()
        fake.stop()
        smi_after = smi()
        if lock is not None:
            lock.close()
    log_copy = out.with_suffix(".server.log")
    if gw.log_path.exists():
        shutil.copyfile(gw.log_path, log_copy)
    slog = B.ServerLog.read(log_copy) if log_copy.exists() else B.ServerLog([])
    summary = analyze_all(turns, slog, args.bin_ms)
    gm: dict[str, Any] = {"available": False}
    if m_start and m_end and m_start.get("log_offset") is not None and m_end.get("log_offset") is not None:
        window = slog.window(m_start["log_offset"], m_end["log_offset"])
        gm = B.gm_compare(m_start.get("series"), m_end.get("series"), B.gm_log_counts(window))
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "started_at": started,
        "wall_s": round(time.monotonic() - t_start, 1),
        "conditions": {
            "server": server, "server_sha1": sha1(server), "ld_library_path": os.environ.get("LD_LIBRARY_PATH"),
            "overrides": overrides, "wav": args.wav, "gpu_lock": lock_mode, "nvidia_smi_before": smi_before,
            "nvidia_smi_after": smi_after, "readyz": readyz, "gateway_exit": rc, "server_log": str(log_copy),
        },
        "grid": {"offsets_ms": parse_range(args.offsets), "first_cps": args.first_cps, "pauses_ms": args.pauses_ms,
                 "repeats": args.repeats, "shuffle_seed": args.shuffle_seed, "cells": len(cells)},
        "metrics_start": (m_start or {}).get("series"), "metrics_end": (m_end or {}).get("series"),
        "gm": gm,
        "summary": summary,
        "turns": B.strip_private(turns),
    }
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    print(json.dumps({k: summary[k] for k in ("turns", "turns_ok", "outcome", "dedup", "measured_offset_ms", "defect", "no_data")}, ensure_ascii=False))
    return exit_code(summary)


def sha1(path: str) -> str | None:
    import hashlib

    try:
        return hashlib.sha1(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def reanalyze(args: argparse.Namespace) -> int:
    report = json.loads(Path(args.reanalyze).read_text(encoding="utf-8"))
    log = args.server_log or report.get("conditions", {}).get("server_log")
    slog = B.ServerLog.read(log)
    report["summary"] = analyze_all(report["turns"], slog, args.bin_ms)
    report["reanalyzed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return exit_code(report["summary"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wav", help="fixture WAV (mono PCM16; resampled to 16 kHz)")
    parser.add_argument("--out", default="var/bench/phase9/p4_session/handoff_sweep.json")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--offsets", default="-400:100:50", help="lo:hi:step in ms, inclusive")
    parser.add_argument("--first-cps", default="1,4")
    parser.add_argument("--pauses-ms", default="0,300,600")
    parser.add_argument("--shuffle-seed", type=int, default=1, help="shuffle each repeat's cells (0: grid order)")
    parser.add_argument("--max-turns", type=int, default=0, help="stop after N cells (smoke)")
    parser.add_argument("--pause", type=float, default=0.5, help="seconds between turns")
    parser.add_argument("--bin-ms", type=float, default=50.0, help="measured-offset bin width")
    parser.add_argument("--server", default="~/build/echobridge/echobridge-server")
    parser.add_argument("--override", action="append", default=[], help="extra KEY=VALUE gateway overrides")
    parser.add_argument("--gpu-lock", default="~/work/p3/gpu.lock")
    parser.add_argument("--lock-wait-s", type=float, default=600.0)
    parser.add_argument("--lock-held", action="store_true", help="the caller holds the GPU lock (flock ... python)")
    parser.add_argument("--no-idle-check", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the grid and the time estimate, no GPU")
    parser.add_argument("--reanalyze", default=None, metavar="SWEEP.json")
    parser.add_argument("--server-log", default=None, help="--reanalyze: the sweep's gateway log copy")
    args = parser.parse_args()
    if args.reanalyze:
        raise SystemExit(reanalyze(args))
    if not args.wav:
        parser.error("--wav is required")
    if args.dry_run:
        cells = make_grid(args)
        if args.max_turns:
            cells = cells[: args.max_turns]
        delays = [est_audio_s("我听到了，") + c["offset_ms"] / 1000.0 for c in cells]
        print(json.dumps({
            "cells": len(cells), "offsets_ms": parse_range(args.offsets), "first_cps": args.first_cps,
            "pauses_ms": args.pauses_ms, "repeats": args.repeats,
            "first_delay_s_for_5cp_phrase": [round(min(delays), 3), round(max(delays), 3)] if delays else None,
            "est_minutes_at_8s_per_turn": round(len(cells) * 8.0 / 60.0, 1),
            "first_cells": cells[:5],
        }, ensure_ascii=False, indent=2))
        raise SystemExit(0)
    raise SystemExit(asyncio.run(live(args)))


if __name__ == "__main__":
    main()
