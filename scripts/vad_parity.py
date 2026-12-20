#!/usr/bin/env python3
"""VAD parity of the C++ gateway against the Python gateway (PHASE9 phase 3 plan §6.2, §9 step 4).

Subcommands (run with ~/.venvs/echobridge/bin/python from the repo root):

  prep            writes the 16 kHz input WAVs under OUT/wav/: v1/<name>.wav (the fixture as the black box loads it,
                  harness.load_pcm16k = tests/blackbox/harness.py:929-958) and v2/<name>.wav (the same plus 900 ms
                  of silence, the tail of harness Ws.say), plus v2/gap600_stop_question.wav (test_audio_asr.py:474:
                  停 cut at 780 ms, 600 ms of silence, the question from 500 ms).
  v1              per-window probability: `echobridge-gateway-tool --vad-dump --offset-ms N` against
                  SileroVAD._probability (silero_vad.onnx through OnnxWrapper, vad.py:284-288) at 8 leading offsets
                  0-30 ms.  Pass: max |dp| <= 1e-5.
  v2              segmentation: the same push sequence through Python SileroVAD (vad.py:136-436) and
                  `--vad-events`, live settings passed explicitly, push 20/40 ms, leading silence 0-1200 ms in 20 ms
                  steps.  Three groups: "live" idle and --playback (the plan's V2); "max2000" = live plus
                  max_speech_ms=2000 (test_audio_asr.py:861-867), idle and --playback, so the max-speech final
                  (vad.py:392-394) fires; "toggle" = live with a per-run playback schedule (--playback-at), the tool
                  calling set_playback before every push as session.py:563 does.  Pass: identical event lists
                  (push, kind, item_id, speech_ms, pcm_bytes, pcm_sha256).  `--reset-trace` runs the
                  reset()/segment() check instead (V2r: idle, --playback and a toggle schedule); `--odd` runs
                  fixed odd/irregular byte pushes (1 .. 4799 B, --push-bytes) instead (V2o).
  params          the tool's effective VadParams (--print-params) against Python Settings(): code defaults with no
                  --param, live settings with them; and VadParams{} == VadParams::from(Settings{}).
  fixtures-dump   §9 step 4: --vad-events --push-ms 20 --lead-ms N --dump-dir on thanks, stop_tingyixia, hotword at
                  every V2 offset; writes OUT/fixtures/manifest_all.jsonl and manifest_hotword.jsonl for
                  echobridge-asr-bench (GPU: run it yourself under flock).  `--playback` runs the same with
                  set_playback(true) into OUT/fixtures_pb/ (full duplex: the stop phrase said while a response
                  plays, test_cancel_duplex_stop.py:1137-1149).
  fixtures-score  reads the asr-bench hyps and applies the step-4 pass rules (`--playback`: of OUT/fixtures_pb/).

Writes raw outputs to OUT (default var/bench/phase9/p3_vad).  Never touches the GPU itself.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

DEFAULT_OUT = ROOT / "var/bench/phase9/p3_vad"
DEFAULT_TOOL = Path(os.path.expanduser("~/build/echobridge/echobridge-gateway-tool"))
FORK_LIBS = Path(os.path.expanduser("~/build/fork-snap/bin"))

BLACKBOX = ["hotword", "not_stop_haoba", "question", "stop_bieshuole", "stop_suffix", "stop_tingyixia", "story",
            "thanks", "weather"]
# bench_gateway.py DEFAULT_WAVS; phase5_question_16k.wav is both "the question WAV" and the first bench WAV
BENCH = ["phase5_question_16k", "phase5_turn", "phase5_turn3", "phase5_turn4"]
V1_OFFSETS = [round(30 * i / 7) for i in range(8)]  # 0 4 9 13 17 21 26 30 ms
V2_LEADS = list(range(0, 1201, 20))
TAIL_MS = 900  # harness Ws.say(tail_silence_ms=900)

# plan §1 Silero bullet (deployment env, checked by name with values hidden): everything else at code defaults
LIVE = {
    "endpoint_ms": 500, "min_speech_ms": 250, "pre_roll_ms": 800, "playback_pre_roll_ms": 300,
    "start_gap_windows": 1, "short_carry_ms": 1000, "tail_pad_ms": 100, "speculative_lead_ms": 150, "start_ms": 64,
    "threshold": 0.5, "start_threshold": 0.35,
}
PY_FIELD = {"threshold": "silero_threshold", "start_threshold": "silero_start_threshold"}


def fixture_sources() -> dict[str, str]:
    src = {n: f"blackbox-audio/{n}.wav" for n in BLACKBOX}
    src.update({n: f"{n}.wav" for n in BENCH})
    return src


def write_wav(path: Path, pcm: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm)


def read_wav(path: Path) -> bytes:
    with wave.open(str(path), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2), path
        return w.readframes(w.getnframes())


def tool_env() -> dict[str, str]:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(FORK_LIBS) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return env


def run_tool(tool: Path, args: list[str]) -> str:
    p = subprocess.run([str(tool), *args], cwd=ROOT, env=tool_env(), capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{tool} {' '.join(args)} -> rc {p.returncode}\n{p.stderr[-2000:]}")
    return p.stdout


def live_settings(extra: dict | None = None):
    from echobridge.config import Settings

    return dataclasses.replace(Settings(), vad_backend="silero",
                               **{PY_FIELD.get(k, "vad_" + k): v for k, v in {**LIVE, **(extra or {})}.items()})


def live_params_args(extra: dict | None = None) -> list[str]:
    out: list[str] = []
    for k, v in {**LIVE, **(extra or {})}.items():
        out += ["--param", f"{k}={v}"]
    return out


# V2 "max2000": the black-box max-speech test's override (test_audio_asr.py:861, ECHOBRIDGE_VAD_MAX_SPEECH_MS=2000)
MAX2000 = {"max_speech_ms": 2000}


def toggle_schedule(wav: str, push_ms: int, lead_ms: int, n_push: int) -> tuple[bool, list[int]]:
    """V2 "toggle": a fixed pseudo-random playback schedule per run (initial state, 8 flip push indices)."""
    import random
    import zlib

    rnd = random.Random(zlib.crc32(f"{Path(wav).name}|{push_ms}|{lead_ms}".encode()))
    return rnd.random() < 0.5, sorted(rnd.sample(range(n_push), min(8, n_push)))


# ---- worker state (one ONNX session per process, as the gateway has one per process) -------------------------

_MODEL = None


def _init_worker() -> None:
    global _MODEL
    import torch
    from silero_vad import load_silero_vad

    torch.set_num_threads(1)
    _MODEL = load_silero_vad(onnx=True)


def _new_vad(settings):
    from echobridge.vad import SileroVAD

    return SileroVAD(settings, model=_MODEL)  # __init__ resets the model state (vad.py:192)


# ---- prep ------------------------------------------------------------------------------------------------------


def cmd_prep(args) -> int:
    from tests.blackbox.harness import load_pcm16k, silence

    out = args.out / "wav"
    srcs = fixture_sources()
    for name, rel in srcs.items():
        pcm = load_pcm16k(rel)
        write_wav(out / "v1" / f"{name}.wav", pcm)
        write_wav(out / "v2" / f"{name}.wav", pcm + silence(TAIL_MS))
    stop, question = load_pcm16k("blackbox-audio/stop_tingyixia.wav"), load_pcm16k("blackbox-audio/question.wav")
    gap = stop[: 32 * 780] + silence(600) + question[32 * 500:]  # test_audio_asr.py:474
    write_wav(out / "v2" / "gap600_stop_question.wav", gap + silence(TAIL_MS))
    rows = []
    for d in ("v1", "v2"):
        for p in sorted((out / d).glob("*.wav")):
            pcm = read_wav(p)
            rows.append({"set": d, "wav": str(p.relative_to(ROOT)), "ms": len(pcm) // 32,
                         "sha256": hashlib.sha256(pcm).hexdigest()})
    (args.out / "wav_inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"prep: {len(rows)} WAVs under {out.relative_to(ROOT)}")
    return 0


# ---- V1 --------------------------------------------------------------------------------------------------------


def _v1_python(wav: str, offset_ms: int) -> list[float]:
    vad = _new_vad(live_settings())
    pcm = b"\x00\x00" * (16 * offset_ms) + read_wav(ROOT / wav)
    return [vad._probability(pcm[i:i + 1024]) for i in range(0, len(pcm) - 1023, 1024)]


def _v1_job(job):
    tool, wav, off = job
    py = _v1_python(wav, off)
    cpp = json.loads(run_tool(Path(tool), ["--vad-dump", wav, "--offset-ms", str(off)]))
    assert cpp["windows"] == len(py), (wav, off, cpp["windows"], len(py))
    d = [abs(a - b) for a, b in zip(cpp["probs"], py)]
    i = max(range(len(d)), key=d.__getitem__) if d else -1
    flips = {str(t): sum((a >= t) != (b >= t) for a, b in zip(cpp["probs"], py)) for t in (0.35, 0.5)}
    return {"wav": wav, "offset_ms": off, "windows": len(py), "max_dp": d[i] if d else 0.0, "at_window": i,
            "p_onnx": py[i] if d else None, "p_cpp": cpp["probs"][i] if d else None,
            "mean_dp": sum(d) / len(d) if d else 0.0, "n_dp_gt_1e-6": sum(x > 1e-6 for x in d), "flips": flips}


def cmd_v1(args) -> int:
    wavs = sorted(str(p.relative_to(ROOT)) for p in (args.out / "wav" / "v1").glob("*.wav"))
    jobs = [(str(args.tool), w, o) for w in wavs for o in V1_OFFSETS]
    with ProcessPoolExecutor(args.jobs, initializer=_init_worker) as ex:
        rows = list(ex.map(_v1_job, jobs))
    (args.out / "v1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    worst = max(rows, key=lambda r: r["max_dp"])
    n_win = sum(r["windows"] for r in rows)
    flips = sum(sum(r["flips"].values()) for r in rows)
    ok = worst["max_dp"] <= 1e-5 and flips == 0
    summary = {"gate": "V1", "pass": ok, "wavs": len(wavs), "offsets_ms": V1_OFFSETS, "runs": len(rows),
               "windows": n_win, "max_dp": worst["max_dp"], "max_at": {k: worst[k] for k in
               ("wav", "offset_ms", "at_window", "p_onnx", "p_cpp")},
               "mean_dp": sum(r["mean_dp"] * r["windows"] for r in rows) / n_win,
               "windows_dp_gt_1e-6": sum(r["n_dp_gt_1e-6"] for r in rows), "threshold_flips_0.35_0.5": flips,
               "per_wav_max_dp": {w: max(r["max_dp"] for r in rows if r["wav"] == w) for w in wavs}}
    (args.out / "v1_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if ok else 1


# ---- V2 --------------------------------------------------------------------------------------------------------


def _py_events(pcm: bytes, step: int, playback: bool, reset_at: set[int], trace: bool,
               extra: dict | None = None, flips: list[int] | None = None, stats: dict | None = None) -> list[dict]:
    """The Python side of one V2 run: `step`-byte pushes through a fresh SileroVAD.

    flips (V2 toggle): playback flips before those push indices and set_playback is called before every push,
    the order of session.py:563 (set_playback, then push).  Playback only matters while idle (start threshold,
    vad.py:311-313), at a start (pre-roll length, vad.py:250-253) and at a final (carry, vad.py:427-432), so stats
    counts flips that hit an open segment and the started/final events seen in the flipped state."""
    vad = _new_vad(live_settings(extra))
    if playback:
        vad.set_playback(True)
    initial = playback
    flip_set = set(flips or [])
    out = []
    for i, off in enumerate(range(0, len(pcm), step)):
        if flips is not None:
            if i in flip_set:
                playback = not playback
                if stats is not None:
                    stats["flips_while_active"] = stats.get("flips_while_active", 0) + bool(vad.active)
            vad.set_playback(playback)
        if i in reset_at:
            vad.reset()
        for ev in vad.push(pcm[off:off + step]):
            if flips is not None and stats is not None and ev.kind in ("started", "final"):
                k = f"{ev.kind}_{'flipped' if playback != initial else 'initial'}_state"
                stats[k] = stats.get(k, 0) + 1
            j = {"push": i, "kind": ev.kind, "item_id": ev.item_id, "speech_ms": ev.speech_ms}
            if ev.kind in ("early", "final"):
                j["pcm_bytes"] = len(ev.pcm)
                j["pcm_sha256"] = hashlib.sha256(ev.pcm).hexdigest()
            out.append(j)
        if trace:
            seg = bytes(vad._segment)
            out.append({"push": i, "kind": "segment", "active": vad.active, "bytes": len(seg),
                        "sha256": hashlib.sha256(seg).hexdigest()})
    return out


def _v2_job(job):
    # group: "live" | "max2000" | "toggle" (V2), "v2r" | "v2r_toggle" (V2r), "v2o"; for the toggle groups the
    # initial playback state comes from toggle_schedule
    group, tool, wav, push_ms, lead_ms, playback, reset_at, trace = job
    extra = MAX2000 if group == "max2000" else None
    pcm = b"\x00\x00" * (16 * lead_ms) + read_wav(ROOT / wav)
    # push_ms < 0 means -push_ms bytes per push (V2o)
    step = 32 * push_ms if push_ms > 0 else -push_ms
    flips = None
    if group in ("toggle", "v2r_toggle"):
        playback, flips = toggle_schedule(wav, push_ms, lead_ms, -(-len(pcm) // step))
    stats: dict = {}
    py = _py_events(pcm, step, playback, set(reset_at), trace, extra, flips, stats)
    push_arg = ["--push-ms", str(push_ms)] if push_ms > 0 else ["--push-bytes", str(-push_ms)]
    a = ["--vad-events", wav, *push_arg, "--lead-ms", str(lead_ms), *live_params_args(extra)]
    if playback:
        a.append("--playback")
    if flips is not None:
        a += ["--playback-at", ",".join(map(str, flips))]
    if reset_at:
        a += ["--reset-at", ",".join(map(str, reset_at))]
    if trace:
        a.append("--segment-trace")
    cpp = [json.loads(line) for line in run_tool(Path(tool), a).splitlines() if line.strip()]
    first_diff = next((k for k, (x, y) in enumerate(zip(py, cpp)) if x != y), None)
    if first_diff is None and len(py) != len(cpp):
        first_diff = min(len(py), len(cpp))
    kinds = {}
    for e in py:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    row = {"group": group, "wav": wav, "push_ms": push_ms, "lead_ms": lead_ms, "playback": playback,
           "reset_at": reset_at, "same": first_diff is None, "n_py": len(py), "n_cpp": len(cpp), "kinds": kinds}
    if extra:
        # finals forced by the max-speech rule (vad.py:392-394): speech reached max_speech_ms
        row["max_speech_finals"] = sum(e["kind"] == "final" and e["speech_ms"] >= extra["max_speech_ms"] for e in py)
    if flips is not None:
        row["flips"] = flips
        row["flips_while_active"] = stats.get("flips_while_active", 0)
        for k in ("started_flipped_state", "final_flipped_state"):
            row[k] = stats.get(k, 0)
    if first_diff is not None:
        row["first_diff"] = first_diff
        row["py"] = py[first_diff:first_diff + 3]
        row["cpp"] = cpp[first_diff:first_diff + 3]
    return row


def cmd_v2(args) -> int:
    wavs = sorted(str(p.relative_to(ROOT)) for p in (args.out / "wav" / "v2").glob("*.wav"))
    if args.reset_trace:
        # V2r: reset() before two pushes inside the speech, segment() traced after every push
        jobs = []
        for w in wavs:
            for push_ms in (20, 40):
                for lead in range(0, 1201, 100):
                    base = (lead + 300) // push_ms
                    for pb in (False, True):
                        jobs.append(("v2r", str(args.tool), w, push_ms, lead, pb, [base + 15, base + 40], True))
                    # the same resets and traces under a toggle schedule (playback flips mixed with resets)
                    jobs.append(("v2r_toggle", str(args.tool), w, push_ms, lead, False, [base + 15, base + 40], True))
        name = "v2r"
    elif args.odd:
        jobs = [("v2o", str(args.tool), w, -b, lead, pb, [], False) for w in wavs
                for b in (1, 7, 333, 641, 1023, 1025, 3201, 4799) for lead in (0, 300, 700, 1100) for pb in (False, True)]
        name = "v2o"
    else:
        jobs = [(g, str(args.tool), w, pm, lead, pb, [], False)
                for g in ("live", "max2000") for w in wavs for pm in (20, 40) for lead in V2_LEADS
                for pb in (False, True)]
        jobs += [("toggle", str(args.tool), w, pm, lead, False, [], False)
                 for w in wavs for pm in (20, 40) for lead in V2_LEADS]
        name = "v2"
    with ProcessPoolExecutor(args.jobs, initializer=_init_worker) as ex:
        rows = list(ex.map(_v2_job, jobs, chunksize=4))
    (args.out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    bad = [r for r in rows if not r["same"]]
    kinds: dict[str, int] = {}
    for r in rows:
        for k, n in r["kinds"].items():
            kinds[k] = kinds.get(k, 0) + n
    by = {}
    for g in dict.fromkeys(r["group"] for r in rows):
        for pm in sorted({r["push_ms"] for r in rows}, key=lambda v: (v < 0, abs(v))):
            size = f"push{pm}ms" if pm > 0 else f"push{-pm}B"
            prefix = "" if g in ("live", "v2r", "v2o") else g + "_"
            toggled = g in ("toggle", "v2r_toggle")
            for pb in ((None,) if toggled else (False, True)):
                sel = [r for r in rows if r["group"] == g and r["push_ms"] == pm and (pb is None or r["playback"] == pb)]
                if not sel:
                    continue
                key = prefix + size + ("" if pb is None else "_playback" if pb else "_idle")
                c = {"runs": len(sel), "identical": sum(r["same"] for r in sel), "events": sum(r["n_py"] for r in sel)}
                if g == "max2000":
                    c["max_speech_finals"] = sum(r["max_speech_finals"] for r in sel)
                    c["runs_with_max_speech_final"] = sum(r["max_speech_finals"] > 0 for r in sel)
                if toggled:
                    c["flips"] = sum(len(r["flips"]) for r in sel)
                    c["flips_while_active"] = sum(r["flips_while_active"] for r in sel)
                    c["runs_starting_in_playback"] = sum(r["playback"] for r in sel)
                    # events that saw the other playback state than the run's initial one
                    c["started_in_flipped_state"] = sum(r["started_flipped_state"] for r in sel)
                    c["final_in_flipped_state"] = sum(r["final_flipped_state"] for r in sel)
                    c["runs_with_flipped_start"] = sum(r["started_flipped_state"] > 0 for r in sel)
                by[key] = c
    groups = {g: {"runs": sum(r["group"] == g for r in rows),
                  "identical": sum(r["group"] == g and r["same"] for r in rows)}
              for g in dict.fromkeys(r["group"] for r in rows)}
    summary = {"gate": name.upper(), "pass": not bad, "wavs": len(wavs), "runs": len(rows),
               "identical": len(rows) - len(bad), "events_compared": sum(r["n_py"] for r in rows),
               "event_kinds": kinds, "groups": groups, "by_condition": by, "live_params": LIVE,
               "max2000_params": {**LIVE, **MAX2000},
               "mismatches": [{k: r[k] for k in ("group", "wav", "push_ms", "lead_ms", "playback", "first_diff")}
                              for r in bad[:20]]}
    (args.out / f"{name}_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k != "live_params"}, ensure_ascii=False))
    return 0 if not bad else 1


# ---- params: one source of defaults (interfaces §6.2) ---------------------------------------------------------


def _tool_params(args, extra_args: list[str]) -> dict:
    wav = str((args.out / "wav" / "v1" / "thanks.wav").relative_to(ROOT))  # any 16 kHz input; only stderr is read
    p = subprocess.run([str(args.tool), "--vad-events", wav, "--push-ms", "20", "--lead-ms", "0", "--print-params",
                        *extra_args], cwd=ROOT, env=tool_env(), capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-2000:])
    return json.loads(next(x for x in p.stderr.splitlines() if x.startswith("{")))


def cmd_params(args) -> int:
    from echobridge.config import Settings

    # every VadParams field (vad.h), each the Settings field of the same name (config.py:87-118)
    fields = ["endpoint_ms", "min_speech_ms", "max_speech_ms", "pre_roll_ms", "playback_pre_roll_ms",
              "long_pre_roll_ms", "long_pre_roll_after_ms", "tail_pad_ms", "speculative_lead_ms",
              "speculative_long_lead_ms", "speculative_long_after_ms", "start_ms", "start_gap_windows",
              "short_carry_ms", "threshold", "start_threshold"]

    def py_params(s) -> dict:
        return {k: getattr(s, PY_FIELD.get(k, "vad_" + k)) for k in fields}

    rows = []
    for name, extra_args, want in (("code_defaults", [], py_params(Settings())),
                                   ("live", live_params_args(), py_params(live_settings())),
                                   ("max2000", live_params_args(MAX2000), py_params(live_settings(MAX2000)))):
        got = _tool_params(args, extra_args)
        diff = {k: {"tool": got["params"].get(k), "python": v} for k, v in want.items() if got["params"].get(k) != v}
        rows.append({"case": name, "source": got["source"], "overrides": got["overrides"],
                     "struct_defaults_equal": got["struct_defaults_equal"], "fields": len(want), "diff": diff,
                     "pass": not diff and got["struct_defaults_equal"] and set(got["params"]) == set(want)})
    summary = {"gate": "params", "pass": all(r["pass"] for r in rows), "cases": rows}
    (args.out / "params_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["pass"] else 1


# ---- offline 3-fixture check (§9 step 4) ------------------------------------------------------------------------

FIXTURES = ["thanks", "stop_tingyixia", "hotword"]


def fixtures_dir(args) -> Path:
    return args.out / ("fixtures_pb" if args.playback else "fixtures")


def cmd_fixtures_dump(args) -> int:
    base = fixtures_dir(args)
    all_rows, hot_rows, events = [], [], []
    for fx in FIXTURES:
        wav = str((args.out / "wav" / "v2" / f"{fx}.wav").relative_to(ROOT))
        for lead in V2_LEADS:
            d = base / fx / f"lead_{lead:04d}"
            shutil.rmtree(d, ignore_errors=True)  # no WAV of an earlier run may survive next to the new manifest
            out = run_tool(args.tool, ["--vad-events", wav, "--push-ms", "20", "--lead-ms", str(lead),
                                       *live_params_args(), "--dump-dir", str(d),
                                       *(["--playback"] if args.playback else [])])
            evs = [json.loads(x) for x in out.splitlines() if x.strip()]
            (d / "events.jsonl").write_text(out)
            for e in evs:
                if e["kind"] != "final":
                    continue
                row = {"id": f"{fx}/lead_{lead:04d}/{e['item_id']}", "wav": f"{fx}/lead_{lead:04d}/{e['item_id']}.wav"}
                events.append({**row, "fixture": fx, "lead_ms": lead, "speech_ms": e["speech_ms"],
                               "pcm_bytes": e["pcm_bytes"], "pcm_sha256": e["pcm_sha256"]})
                all_rows.append(row)
                if fx == "hotword":
                    hot_rows.append(row)
    (base / "manifest_all.jsonl").write_text("".join(json.dumps(r) + "\n" for r in all_rows))
    (base / "manifest_hotword.jsonl").write_text("".join(json.dumps(r) + "\n" for r in hot_rows))
    (base / "finals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in events))
    print(f"fixtures-dump: {len(all_rows)} finals ({len(hot_rows)} hotword) under {base.relative_to(ROOT)}")
    return 0


def _norm(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text or "")  # test_audio_asr.py norm()


def _similar(a: str, b: str) -> float:
    import difflib

    return difflib.SequenceMatcher(None, _norm(a), _norm(b)).ratio()


def _hyps(path: Path) -> dict[str, str]:
    return {j["id"]: j["text"] for j in (json.loads(x) for x in path.read_text().splitlines() if x.strip())}


def cmd_fixtures_score(args) -> int:
    base = fixtures_dir(args)
    finals = [json.loads(x) for x in (base / "finals.jsonl").read_text().splitlines() if x.strip()]
    fast, seq = _hyps(base / "hyp_fast.jsonl"), _hyps(base / "hyp_seq.jsonl")
    hfast, hseq = _hyps(base / "hyp_hotword_fast.jsonl"), _hyps(base / "hyp_hotword_seq.jsonl")
    min_speech = LIVE["min_speech_ms"]
    per = {fx: {"runs": 0, "pass": 0, "fail": [], "short_segment_leads": []} for fx in FIXTURES}
    texts: dict[str, dict[str, int]] = {}
    rows = []
    for fx in FIXTURES:
        for lead in V2_LEADS:
            segs = [f for f in finals if f["fixture"] == fx and f["lead_ms"] == lead]
            # Plan §9 step 4 scores the text of every dumped segment.  The session itself transcribes a final only
            # with pcm and speech_ms >= min (session.py:595); a shorter one is reported "empty speech" and carried.
            # thanks/stop_tingyixia do that at ~30% / ~10% of alignments in Python too (PHASE9.md:192): counted,
            # not failed here (V2 shows the events equal Python's at every offset).
            row = {"fixture": fx, "lead_ms": lead, "finals": len(segs), "segments": []}
            ok = len(segs) == 1
            for f in segs:
                i = f["id"]
                transcribed = f["pcm_bytes"] > 0 and f["speech_ms"] >= min_speech
                if not transcribed:
                    per[fx]["short_segment_leads"].append(lead)
                s = {"id": i, "speech_ms": f["speech_ms"], "session_transcribes": transcribed,
                     "fast": fast.get(i), "seq": seq.get(i), "fast_eq_seq": fast.get(i) == seq.get(i)}
                t = fast.get(i) or ""
                if fx == "thanks":
                    good = _similar(t, "谢谢你") >= 0.8 and _norm(t).startswith("谢谢")  # test_audio_asr.py:266-271
                elif fx == "stop_tingyixia":
                    good = "停一下" in t  # test_cancel_duplex_stop.py:1149
                else:
                    s["hot_fast"], s["hot_seq"] = hfast.get(i), hseq.get(i)
                    s["hot_fast_eq_seq"] = hfast.get(i) == hseq.get(i)
                    h = hfast.get(i) or ""
                    good = ("溟月" not in t and "溟月" in h and "你还记得" in _norm(h)
                            and "溟月" not in (seq.get(i) or "") and "溟月" in (hseq.get(i) or ""))
                    s["plain_has_nihaijide"] = "你还记得" in _norm(t)
                # fast = seq is the plan's rule for thanks/stop_tingyixia; for hotword it is reported only
                ok = ok and good and (fx == "hotword" or s["fast_eq_seq"])
                per[fx]["fast_eq_seq"] = per[fx].get("fast_eq_seq", 0) + s["fast_eq_seq"]
                if fx == "hotword":
                    per[fx]["hot_fast_eq_seq"] = per[fx].get("hot_fast_eq_seq", 0) + s["hot_fast_eq_seq"]
                    per[fx]["plain_has_nihaijide"] = per[fx].get("plain_has_nihaijide", 0) + s["plain_has_nihaijide"]
                row["segments"].append(s)
                key = fx + ": " + t + (" | hot: " + (hfast.get(i) or "") if fx == "hotword" else "")
                texts.setdefault(fx, {})
                texts[fx][key] = texts[fx].get(key, 0) + 1
            row["pass"] = ok
            per[fx]["runs"] += 1
            per[fx]["pass"] += ok
            if not ok:
                per[fx]["fail"].append(lead)
            rows.append(row)
    (base / "score.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    summary = {"gate": "fixtures-offline" + ("-playback" if args.playback else ""),
               "pass": all(v["pass"] == v["runs"] for v in per.values()), "playback": args.playback,
               "per_fixture": per, "distinct_texts": texts}
    (base / "score_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if summary["pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["prep", "v1", "v2", "params", "fixtures-dump", "fixtures-score"])
    ap.add_argument("--tool", type=Path, default=DEFAULT_TOOL)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--reset-trace", action="store_true", help="v2: the reset()/segment() variant (V2r)")
    ap.add_argument("--odd", action="store_true", help="v2: odd/irregular byte pushes (V2o)")
    ap.add_argument("--playback", action="store_true",
                    help="fixtures-dump/-score: set_playback(true) for the whole run, into OUT/fixtures_pb")
    args = ap.parse_args()
    args.out = args.out.resolve()
    return {"prep": cmd_prep, "v1": cmd_v1, "v2": cmd_v2, "params": cmd_params, "fixtures-dump": cmd_fixtures_dump,
            "fixtures-score": cmd_fixtures_score}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
