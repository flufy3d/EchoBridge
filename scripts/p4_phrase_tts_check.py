#!/usr/bin/env python3
"""PHASE9 Phase 4 steps 5 and 5b: the phrase TTS check (G-Q3) and the coverage pre-check.

Plan ``var/bench/phase9/phase4_plan.md`` rev. 5 §8.5, §11 steps 5 and 5b; contract ``phase4_interfaces.md`` rev. 5
§8.4a, §8.6, A24, A25.

Step 5b (rev. 5, D9, D10), the G-Q3 path in force:

    python scripts/p4_phrase_tts_check.py --pacer-run RUN.jsonl --gen-p50-ms 30.7 --out OUT.json
            [--ttft P4_CONTINUATION.json] [--gen-ms-from EVAL.jsonl] [--phrase-counts EVAL.jsonl] [--g-floor-ms 300]

  RUN.jsonl   ``echobridge-gateway-tool --speech-check phrase_audio`` rows (one per synthesis through the production
              TtsWorker + Pacer with the D10 trim; contract §8.4a).  Rows with ``synthesized`` false (an LRU replay)
              or a hop that did not end Done are excluded and counted.
  G-Q3 rev. 5 over the gated texts (every text except the four diagnostic ones), pooled syntheses:
              frame-cap rate <= 1 %, and gen p50 (--gen-p50-ms, step 4 idle) + p50(submit_to_first_audible_ms)
              <= 450 ms.  submit_to_first_audible_ms is measured on the sent frames by the plan §6.1 rule, so nothing
              is summed from parts and no pacer constant is added.
  --ttft      re-computes the coverage prediction from the post-trim timings (recorded only, D9; see
              pacer_coverage for the model).  It never changes the exit code.

Step 5 (rev. 4, kept for the record; its stop rule is gone, A25):

    python scripts/p4_phrase_tts_check.py RUN.jsonl WAV_DIR --out OUT.json [--ttft P4_CONTINUATION.json]
            [--gateway-tool BIN --silero GGUF] [--g-floor-ms 300]
            [--phrase-counts EVAL.jsonl] [--gen-ms-from EVAL.jsonl | --gen-ms MS] [--env-file FILE] [--libs DIR]

Inputs
  RUN.jsonl   ``echobridge-tts-runaway --wav-all`` output (one ``{"event":"synth",...}`` line per synthesis: text,
              seed, frames, eos, cap, audio_s, total_ms, first_chunk_ms, limit, text_tokens, wav).  Only
              ``phase == "test"`` lines are analysed (the greeting pins are not).
  WAV_DIR     the WAVs (24 kHz mono s16), found by the basename of each line's ``wav``.
  --ttft      step 4b's ``p4_continuation.json``: per line ``clean``, ``phrase``, ``first_content_ms`` and
              ``release_after_write_ms`` (TTFT + dedup hold, from the request write).  Turns the pre-check on.
  --gateway-tool / --silero   ``--vad-dump`` on a 16 kHz resample of every WAV (the Silero speech share).
  --phrase-counts   a ``--preempt-eval`` output (step 4's held-out Q4_K_M run): the phrase frequencies, used to
              confirm that the gated texts are its top-20 accepted phrases and for the frequency-weighted figures.
  --gen-ms-from     a ``--preempt-eval`` output with per-id ``gen_ms`` (step 4b's subset eval), joined to the
              ``--ttft`` lines by id.  Without it every turn uses ``--gen-ms`` (default 30.7 = step 4 idle p50).
  --env-file  the deployment env file (KEY=rest).  Only ``ECHOBRIDGE_SILERO_THRESHOLD`` is taken from it, passed to
              ``--voices-check config`` in a child environment, and the effective threshold is kept in memory: its
              value is never printed or written (rule: no env-file values in outputs).  Without it, the code
              default 0.5 (config.cpp:652) is used.

Every number uses the nearest-rank percentile (bench_gateway.py's rule); ``median`` is statistics.median.

Rules (plan §6.1, §8.5)
  audible frame   a 20 ms frame (480 samples from sample 0, the pacer's frame grid; the last partial frame zero-
                  padded as the pacer pads the hop's tail) with RMS >= max(100, 5 % of the WAV's loudest frame)
  leading silence offset of the first audible frame; trailing silence: PCM end - end of the last audible frame
  Silero speech   >= 8 windows (512 samples at 16 kHz = 32 ms each) with probability >= the threshold
  G-Q3            over the gated phrases (every text except the four diagnostic ones), pooled syntheses:
                  frame-cap rate <= 1 %, and first packet p50 + leading silence p50 + 20 ms <= 450 ms

Coverage pre-check (plan §8.5; the model is written out in ``coverage.model`` of the output)
  For every clean step-4b turn i (attempts 1, not stalled) and every synthesis j of that turn's phrase, on the
  server timeline from t0 (completed):
    t_gen   = gen_ms_i                       P ready; P submitted to an idle TTS worker, the POST written 1 ms later
    t_rel   = t_gen + 1 + release_after_write_ms_i                    first released cloud text
    t_f0    = t_gen + first_chunk_ms_j                                P's frame 0 (the pacer sends at first PCM)
    n_P     = floor(bytes_j / 960)                                    P's full frames = chunk_frames[0]
    T_Pend  = max(t_f0 + 20 n_P, t_gen + total_ms_j + 20)             playback end of P's last full frame
    t_J     = max(t_rel + H, t_gen + total_ms_j + fp_cont)            the junction frame (continuation audio);
                                                                     the FIFO worker runs it after P's synthesis
    wait    = T_Pend < t_rel                 the junction hole starts before the release (plan §6.1 rule 3)
    span    = (T_Pend - P's last audible end) + (t_J - T_Pend) + lead_cont   the silent span across the junction
    wait_ok at G  = wait and t_J - T_Pend > 20 and span >= G (G = --g-floor-ms, the pessimistic floor)
  Two hand-off cases: central (H = 150 ms, the middle of Phase 3's measured formal - text p50 105.4-195.4 ms;
  fp_cont and lead_cont = the gated phrases' first-packet and leading-silence p50) and optimistic (H = fp_cont =
  the fastest measured first packet, lead_cont = 0).  The share is per clean turn (each turn weighted 1/n, its
  syntheses averaged).  The stop rule uses the central share.

Exit: 0 pass; 1 input or tool error; 2 G-Q3 failed; 4 usage.  Rev. 5 (D9, A25): exit 3 (the pre-check's > 2 % stop
rule) is gone in both paths; the prediction is recorded only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

DIAGNOSTIC_TEXTS = ["嗯嗯，", "啊，", "「好」，", "好的，"]   # plan §8.5: recorded, not gated
SR = 24000
FRAME = 480                      # 20 ms at 24 kHz
FRAME_BYTES = 960
SILERO_WINDOW = 512              # samples at 16 kHz
SILERO_MIN_WINDOWS = 8           # >= 256 ms of speech
DEFAULT_SILERO_THRESHOLD = 0.5   # config.cpp:652
GQ3_CAP_RATE_MAX = 0.01
GQ3_PERCEIVED_MAX_MS = 450.0
PACER_MS = 20.0
STOP_SHARE = 0.02
POST_OVERHEAD_MS = 1.0           # plan §2.1: cloud POST written < 1 ms after P (warm keep-alive socket)
CENTRAL_HANDOFF_MS = 150.0       # middle of Phase 3's formal - text p50 range 105.4-195.4 ms (plan §1)


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:   # usage errors exit 4 (2 is the G-Q3 verdict)
        self.print_usage(sys.stderr)
        sys.stderr.write(f"{self.prog}: error: {message}\n")
        raise SystemExit(4)


def nearest_rank(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = max(1, math.ceil(p * len(s)))
    return s[min(k, len(s)) - 1]


def dist(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    return {"n": len(values), "min": round(min(values), 3), "p50": round(nearest_rank(values, 0.5), 3),
            "median": round(statistics.median(values), 3), "p90": round(nearest_rank(values, 0.9), 3),
            "p95": round(nearest_rank(values, 0.95), 3), "max": round(max(values), 3),
            "mean": round(statistics.fmean(values), 3)}


def cp_len(s: str) -> int:
    return len(s)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != SR:
            raise ValueError(f"{path}: not 24 kHz mono s16")
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype="<i2").astype(np.int16)


def edge_silence(pcm: np.ndarray) -> dict[str, Any]:
    n = int(pcm.size)
    n_frames = (n + FRAME - 1) // FRAME
    padded = np.zeros(n_frames * FRAME, dtype=np.float64)
    padded[:n] = pcm.astype(np.float64)
    rms = np.sqrt(np.mean(padded.reshape(n_frames, FRAME) ** 2, axis=1)) if n_frames else np.zeros(0)
    loudest = float(rms.max()) if n_frames else 0.0
    thr = max(100.0, 0.05 * loudest)
    aud = np.nonzero(rms >= thr)[0]
    dur_ms = n * 1000.0 / SR
    if aud.size == 0:
        return {"samples": n, "duration_ms": dur_ms, "frames20": n_frames, "audible_frames": 0,
                "first_audible": None, "last_audible": None, "lead_ms": dur_ms, "trail_ms": 0.0,
                "last_audible_end_ms": 0.0, "loudest_rms": loudest, "threshold_rms": thr}
    first, last = int(aud[0]), int(aud[-1])
    last_end = min(dur_ms, (last + 1) * PACER_MS)
    return {"samples": n, "duration_ms": dur_ms, "frames20": n_frames, "audible_frames": int(aud.size),
            "first_audible": first, "last_audible": last, "lead_ms": first * PACER_MS,
            "trail_ms": max(0.0, dur_ms - last_end), "last_audible_end_ms": last_end, "loudest_rms": loudest,
            "threshold_rms": thr}


def read_env_file(path: Path) -> dict[str, str]:
    """phase9_gateway.sh load_env / harness.py read_env_file: KEY = text before the first '=', value = the rest."""
    env: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        env[key] = value
    return env


def production_threshold(tool: str, libs: str, env_file: Path) -> float:
    """--voices-check config with only ECHOBRIDGE_SILERO_THRESHOLD from the env file; the value stays in memory."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("ECHOBRIDGE_")}
    env["LD_LIBRARY_PATH"] = libs
    file_env = read_env_file(env_file)
    if "ECHOBRIDGE_SILERO_THRESHOLD" in file_env:
        env["ECHOBRIDGE_SILERO_THRESHOLD"] = file_env["ECHOBRIDGE_SILERO_THRESHOLD"]
    r = subprocess.run([tool, "--voices-check", "config"], env=env, capture_output=True, timeout=60)
    if r.returncode != 0:
        raise SystemExit(f"--voices-check config failed rc={r.returncode} (output not shown: it may echo env values)")
    try:
        j = json.loads(r.stdout.decode("utf-8", "replace"))
        value = float(j["settings"]["silero_threshold"])
    except (ValueError, KeyError, TypeError):
        # no detail: the text could carry env values
        raise SystemExit("--voices-check config: no settings.silero_threshold in its JSON") from None
    del j, r
    return value


def silero_probs(tool: str, model: str, libs: str, pcm24: np.ndarray, tmp: Path, name: str) -> list[float]:
    from scipy.signal import resample_poly

    x = resample_poly(pcm24.astype(np.float64), 2, 3)
    x16 = np.clip(np.round(x), -32768, 32767).astype("<i2")
    wav_path = tmp / f"{name}.16k.wav"
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(x16.tobytes())
    out = tmp / f"{name}.vad.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ECHOBRIDGE_")}
    env["LD_LIBRARY_PATH"] = libs
    r = subprocess.run([tool, "--vad-dump", str(wav_path), "--model", model, "--out", str(out)], env=env,
                       capture_output=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"--vad-dump {name} rc={r.returncode}: {r.stderr.decode('utf-8', 'replace')[-300:]}")
    j = json.loads(out.read_text(encoding="utf-8"))
    wav_path.unlink(missing_ok=True)
    out.unlink(missing_ok=True)
    return [float(p) for p in j["probs"]]


def text_stats(rows: list[dict[str, Any]], thresholds: dict[str, float]) -> dict[str, Any]:
    n = len(rows)
    cap = sum(1 for r in rows if r["cap"])
    eos = sum(1 for r in rows if r["eos"])
    out: dict[str, Any] = {
        "n": n, "eos": eos, "eos_rate": round(eos / n, 4) if n else None, "cap": cap,
        "cap_rate": round(cap / n, 4) if n else None,
        "audio_s": dist([r["audio_s"] for r in rows]),
        "first_packet_ms": dist([r["first_chunk_ms"] for r in rows]),
        "total_ms": dist([r["total_ms"] for r in rows]),
        "codec_frames": dist([float(r["frames"]) for r in rows]),
        "lead_ms": dist([r["edge"]["lead_ms"] for r in rows]),
        "trail_ms": dist([r["edge"]["trail_ms"] for r in rows]),
        "no_audible_frame": sum(1 for r in rows if r["edge"]["audible_frames"] == 0),
        "pcm_bytes_mod_960_zero": sum(1 for r in rows if r["bytes"] % FRAME_BYTES == 0),
        "pcm_bytes_mod_960_values": sorted({r["bytes"] % FRAME_BYTES for r in rows}),
        "frame_limit": sorted({r.get("limit", 0) for r in rows}),
        "text_tokens": sorted({r.get("text_tokens", 0) for r in rows}),
    }
    out["pcm_bytes_mod_960_zero_share"] = round(out["pcm_bytes_mod_960_zero"] / n, 4) if n else None
    if rows and "speech_windows" in rows[0]:
        for label in thresholds:
            k = sum(1 for r in rows if r["speech_windows"][label] >= SILERO_MIN_WINDOWS)
            out[f"silero_speech_share_{label}"] = round(k / n, 4)
        out["silero_speech_windows_production"] = dist([float(r["speech_windows"]["production"]) for r in rows])
    return out


def perceived(st: dict[str, Any]) -> float | None:
    fp, ld = st["first_packet_ms"].get("p50"), st["lead_ms"].get("p50")
    return None if fp is None or ld is None else round(fp + ld + PACER_MS, 3)


def coverage(gated: dict[str, list[dict[str, Any]]], ttft_path: Path, gen_ms_map: dict[str, float],
             gen_ms_default: float, g_floor: float, weights: dict[str, float]) -> dict[str, Any]:
    data = json.loads(ttft_path.read_text(encoding="utf-8"))
    items = data["items"]
    clean = [it for it in items if it.get("clean") and it.get("release_after_write_ms") is not None]
    all_rows = [r for rows in gated.values() for r in rows]
    fp_p50 = nearest_rank([r["first_chunk_ms"] for r in all_rows], 0.5)
    fp_min = min(r["first_chunk_ms"] for r in all_rows)
    lead_p50 = nearest_rank([r["edge"]["lead_ms"] for r in all_rows], 0.5)
    cases = {
        "central": {"handoff_ms": CENTRAL_HANDOFF_MS, "fp_cont_ms": fp_p50, "lead_cont_ms": lead_p50},
        "optimistic": {"handoff_ms": fp_min, "fp_cont_ms": fp_min, "lead_cont_ms": 0.0},
    }

    def one(it: dict[str, Any], r: dict[str, Any], case: dict[str, float]) -> dict[str, Any]:
        t_gen = gen_ms_map.get(it["id"], gen_ms_default)
        t_rel = t_gen + POST_OVERHEAD_MS + float(it["release_after_write_ms"])
        t_f0 = t_gen + r["first_chunk_ms"]
        n_p = r["bytes"] // FRAME_BYTES
        synth_end = t_gen + r["total_ms"]
        t_pend = max(t_f0 + PACER_MS * n_p, synth_end + PACER_MS)
        t_j = max(t_rel + case["handoff_ms"], synth_end + case["fp_cont_ms"])
        e = r["edge"]
        if e["last_audible"] is None:
            last_aud_end = t_pend - PACER_MS * n_p
        elif e["last_audible"] < n_p:
            last_aud_end = t_pend - PACER_MS * (n_p - (e["last_audible"] + 1))
        else:
            last_aud_end = t_pend   # audible P audio in the remainder: it rides in the junction frame
        hole = t_j - t_pend
        wait = t_pend < t_rel
        span = (t_pend - last_aud_end) + hole + case["lead_cont_ms"]
        return {"wait": wait, "hole": hole, "span": span, "t_pend": t_pend, "t_rel": t_rel,
                "wait_ok_g": wait and hole > PACER_MS and span >= g_floor,
                "server_hole": wait and hole >= 300.0, "synth_behind": synth_end + PACER_MS > t_f0 + PACER_MS * n_p}

    def per_turn(pool: dict[str, list[dict[str, Any]]], turn_phrase: str | None, case: dict[str, float],
                 it: dict[str, Any]) -> dict[str, float]:
        if turn_phrase is not None:
            mix = [(1.0, pool[turn_phrase])]
        else:
            tot = sum(weights.get(p, 0.0) for p in pool) or float(len(pool))
            mix = [((weights.get(p, 0.0) if weights else 1.0) / tot, rows) for p, rows in pool.items()]
        acc = {"wait": 0.0, "wait_ok_g": 0.0, "server_hole": 0.0, "synth_behind": 0.0}
        for w, rows in mix:
            for r in rows:
                o = one(it, r, case)
                for k in acc:
                    acc[k] += w * (1.0 if o[k] else 0.0) / len(rows)
        return acc

    out: dict[str, Any] = {
        "model": {
            "t0": "completed (server ResponseCtx::t_completed)",
            "gen_ms": "per turn from --gen-ms-from (step 4b subset eval), else --gen-ms",
            "post_overhead_ms": POST_OVERHEAD_MS,
            "release": "t_gen + post_overhead + release_after_write_ms (step 4b: TTFT + dedup hold, warm socket)",
            "p_first_frame": "t_gen + first_chunk_ms (idle worker at a half-duplex final; pacer sends at first PCM)",
            "p_end": "max(t_f0 + 20 * floor(bytes/960), t_gen + total_ms + 20)",
            "junction_frame": "max(t_rel + handoff, t_gen + total_ms + fp_cont)",
            "wait": "P's end (the junction hole's start) < t_rel",
            "span": "(P end - P's last audible frame end) + junction hole + lead_cont",
            "wait_ok_at_g": "wait and hole > 20 ms and span >= g_floor_ms",
            "server_hole": "wait and hole >= 300 ms (what the server's /metrics wait_ok counter would count)",
            "cases": {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in cases.items()},
            "g_floor_ms": g_floor,
            "turn_phrase": "primary: each turn with its own step-4b phrase; also frequency-weighted (--phrase-counts)",
        },
        "clean_turns": len(clean),
        "turns_total": len(items),
        "ttft_first_content_ms": dist([float(it["first_content_ms"]) for it in clean]),
        "release_after_write_ms": dist([float(it["release_after_write_ms"]) for it in clean]),
        "gen_ms_used": dist([gen_ms_map.get(it["id"], gen_ms_default) for it in clean]),
        "gen_ms_from_eval": sum(1 for it in clean if it["id"] in gen_ms_map),
    }
    # per phrase: P's end and the release it can cover
    ph: dict[str, Any] = {}
    for p, rows in gated.items():
        ends = [max(r["first_chunk_ms"] + PACER_MS * (r["bytes"] // FRAME_BYTES), r["total_ms"] + PACER_MS)
                for r in rows]
        ph[p] = {"code_points": cp_len(p), "n_syntheses": len(rows),
                 "p_end_after_gen_ms": dist(ends),
                 "covers_release_after_write_up_to_ms": dist([e - POST_OVERHEAD_MS for e in ends]),
                 "turns_with_this_phrase": sum(1 for it in clean if it.get("phrase") == p)}
    out["phrases"] = ph

    for case_name, case in cases.items():
        for mode in ("own_phrase", "frequency_weighted"):
            if mode == "frequency_weighted" and not weights:
                continue
            per = []
            for it in clean:
                tp = it.get("phrase") if mode == "own_phrase" else None
                if tp is not None and tp not in gated:
                    raise SystemExit(f"turn {it['id']} phrase is not in the gated syntheses")
                per.append(per_turn(gated, tp, case, it))
            n = len(per)
            res = {k: round(sum(p[k] for p in per) / n, 4) for k in per[0]} if n else {}
            # bootstrap over turns (the syntheses stay averaged per turn)
            rng = random.Random(20261220)
            boots = []
            vals = [p["wait_ok_g"] for p in per]
            for _ in range(2000):
                s = [vals[rng.randrange(n)] for _ in range(n)]
                boots.append(sum(s) / n)
            res["wait_ok_g_bootstrap_95"] = [round(nearest_rank(boots, 0.025), 4), round(nearest_rank(boots, 0.975), 4)]
            res["turns_with_any_wait_ok_g"] = sum(1 for p in per if p["wait_ok_g"] > 0)
            res["turns_with_wait_ok_g_over_half_of_syntheses"] = sum(1 for p in per if p["wait_ok_g"] > 0.5)
            out[f"{case_name}_{mode}"] = res
    share = out["central_own_phrase"]["wait_ok_g"]
    out["predicted_wait_ok_share"] = share
    out["predicted_wait_ok_share_optimistic"] = out["optimistic_own_phrase"]["wait_ok_g"]
    out["stop_rule"] = (f"rev. 4: > {STOP_SHARE:.0%} of clean turns at the {g_floor:.0f} ms floor (central case); "
                        "rev. 5 (D9, A25): removed, recorded only")
    out["stop"] = share > STOP_SHARE   # what the rev. 4 rule would have said; changes no exit code
    out["g_l4a_at_risk"] = share > 0
    return out

# ---- step 5b: --pacer-run (G-Q3 rev. 5 and the post-trim coverage prediction) --------------------------------

PACER_ROW_KEYS = ("submit_to_first_frame_ms", "submit_to_first_audible_ms", "lead_sent_ms", "lead_trim_ms", "frames",
                  "capped", "eos", "pcm_bytes", "bytes_mod_960")


def pacer_text_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if not n:
        return {"n": 0}
    cap = sum(1 for r in rows if r["capped"])
    eos = sum(1 for r in rows if r["eos"])
    aud = [r for r in rows if r["first_audible_frame"] >= 0]
    out: dict[str, Any] = {
        "n": n, "cap": cap, "cap_rate": round(cap / n, 4), "eos": eos, "eos_rate": round(eos / n, 4),
        "submit_to_first_frame_ms": dist([r["submit_to_first_frame_ms"] for r in rows if r["submit_to_first_frame_ms"] >= 0]),
        "submit_to_first_audible_ms": dist([r["submit_to_first_audible_ms"] for r in aud]),
        "lead_sent_ms": dist([r["lead_sent_ms"] for r in aud]),
        "lead_sent_frames": dist([float(r["lead_sent_frames"]) for r in aud]),
        "lead_trim_ms": dist([r["lead_trim_ms"] for r in rows]),
        "raw_lead_ms": dist([r["raw_lead_ms"] for r in aud]),
        "first_packet_ms": dist([r["submit_to_first_pcm_ms"] for r in rows if r["submit_to_first_pcm_ms"] >= 0]),
        "synth_end_ms": dist([r["submit_to_synth_end_ms"] for r in rows if r["submit_to_synth_end_ms"] >= 0]),
        "audio_sent_ms": dist([20.0 * r["sent_frames"] for r in rows]),
        "audio_raw_ms": dist([r["pcm_bytes"] / 48.0 for r in rows]),
        "trail_sent_ms": dist([r["trail_sent_ms"] for r in aud]),
        "frames": dist([float(r["frames"]) for r in rows]),
        "no_audible_frame": n - len(aud),
        "trim_shape_ok": sum(1 for r in rows if r["trim_shape_ok"]),
        "trimmed_hops": sum(1 for r in rows if r["lead_trim_ms"] > 0),
        "underruns_total": sum(int(r["underruns"]) for r in rows),
        "holes_total": sum(int(r["holes"]) for r in rows),
        "pcm_bytes_mod_960_zero": sum(1 for r in rows if r["bytes_mod_960"] == 0),
        "pcm_bytes_mod_960_values": sorted({int(r["bytes_mod_960"]) for r in rows}),
    }
    out["pcm_bytes_mod_960_zero_share"] = round(out["pcm_bytes_mod_960_zero"] / n, 4)
    return out


def pacer_coverage(gated: dict[str, list[dict[str, Any]]], ttft_path: Path, gen_ms_map: dict[str, float],
                   gen_ms_default: float, g_floor: float, weights: dict[str, float]) -> dict[str, Any]:
    """The step-5 model with the measured post-trim P timeline (every offset from P's submit = t_gen):

    t_rel   = t_gen + 1 + release_after_write_ms_i                      first released cloud text
    T_Pend  = t_gen + t_last_full_frame_ms_j + 20                      playback end of P's last whole frame (frame
              chunk_frames[0] - 1, sent through the real pacer; the remainder rides in the junction frame)
    t_synth = t_gen + submit_to_synth_end_ms_j                          P's synthesis end (the FIFO worker then
              starts the continuation's first chunk)
    t_J     = max(t_rel + H, t_synth + fp_cont)                         the continuation's first frame
    hole    = t_J - T_Pend;  wait = T_Pend < t_rel
    last    = t_gen + t_last_audible_frame_ms_j + 20 if P's last audible frame is a whole one, else T_Pend
    span    = (T_Pend - last) + max(0, hole) + lead_cont
    wait_ok at G = wait and hole > 20 and span >= G
    The continuation's first chunk is NOT trimmed (the hop's trim ended at P's onset), so lead_cont is a raw TTS
    leading silence: central = p50 of raw_lead_ms over the gated syntheses (lead_trim_ms + 20 x first audible
    frame), optimistic = 0.  Central H = 150 ms (Phase 3 formal - text p50 middle), fp_cont = the gated first
    packet p50; optimistic H = fp_cont = the fastest first packet.
    """
    data = json.loads(ttft_path.read_text(encoding="utf-8"))
    items = data["items"]
    clean = [it for it in items if it.get("clean") and it.get("release_after_write_ms") is not None]
    all_rows = [r for rows in gated.values() for r in rows]
    fps = [r["submit_to_first_pcm_ms"] for r in all_rows if r["submit_to_first_pcm_ms"] >= 0]
    fp_p50, fp_min = nearest_rank(fps, 0.5), min(fps)
    raw_lead_p50 = nearest_rank([r["raw_lead_ms"] for r in all_rows if r["raw_lead_ms"] >= 0], 0.5)
    cases = {
        "central": {"handoff_ms": CENTRAL_HANDOFF_MS, "fp_cont_ms": fp_p50, "lead_cont_ms": raw_lead_p50},
        "optimistic": {"handoff_ms": fp_min, "fp_cont_ms": fp_min, "lead_cont_ms": 0.0},
    }

    def one(it: dict[str, Any], r: dict[str, Any], case: dict[str, float]) -> dict[str, Any]:
        t_gen = gen_ms_map.get(it["id"], gen_ms_default)
        t_rel = t_gen + POST_OVERHEAD_MS + float(it["release_after_write_ms"])
        t_synth = t_gen + r["submit_to_synth_end_ms"]
        if r["p_full_frames"] >= 1 and r["t_last_full_frame_ms"] >= 0:
            # Bench simulated playback: frame 0 and 1 burst back-to-back after first-frame underrun, so
            # frame n-1 ends at max(first_frame + 20*n, t_last_full_frame + 20) (review SP-1).
            t_pend = t_gen + max(r["submit_to_first_frame_ms"] + PACER_MS * r["p_full_frames"],
                                 r["t_last_full_frame_ms"] + PACER_MS)
        else:
            t_pend = t_synth   # P shorter than one frame after the trim: its bytes ride in the junction frame
        t_j = max(t_rel + case["handoff_ms"], t_synth + case["fp_cont_ms"])
        la, nf = r["last_audible_frame"], r["p_full_frames"]
        if 0 <= la < nf:
            last_end = t_gen + max(r["submit_to_first_frame_ms"] + PACER_MS * (la + 1),
                                   r["t_last_audible_frame_ms"] + PACER_MS)
        else:
            last_end = t_pend
        hole = t_j - t_pend
        wait = t_pend < t_rel
        span = (t_pend - last_end) + max(0.0, hole) + case["lead_cont_ms"]
        return {"wait": wait, "wait_ok_g": wait and hole > PACER_MS and span >= g_floor,
                "server_hole": wait and hole >= 300.0, "p_end_ms": t_pend, "hole": hole, "span": span}

    def per_turn(turn_phrase: str | None, case: dict[str, float], it: dict[str, Any]) -> dict[str, float]:
        if turn_phrase is not None:
            mix = [(1.0, gated[turn_phrase])]
        else:
            tot = sum(weights.get(p, 0.0) for p in gated) or float(len(gated))
            mix = [((weights.get(p, 0.0) if weights else 1.0) / tot, rows) for p, rows in gated.items()]
        acc = {"wait": 0.0, "wait_ok_g": 0.0, "server_hole": 0.0}
        for w, rows in mix:
            for r in rows:
                o = one(it, r, case)
                for k in acc:
                    acc[k] += w * (1.0 if o[k] else 0.0) / len(rows)
        return acc

    out: dict[str, Any] = {
        "model": {"doc": pacer_coverage.__doc__, "post_overhead_ms": POST_OVERHEAD_MS, "g_floor_ms": g_floor,
                  "cases": {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in cases.items()},
                  "turn_phrase": "primary: each turn with its own step-4b phrase; also frequency-weighted"},
        "recorded_only": "rev. 5 (D9, A25): no stop rule, no exit code",
        "clean_turns": len(clean), "turns_total": len(items),
        "ttft_first_content_ms": dist([float(it["first_content_ms"]) for it in clean]),
        "release_after_write_ms": dist([float(it["release_after_write_ms"]) for it in clean]),
        "gen_ms_used": dist([gen_ms_map.get(it["id"], gen_ms_default) for it in clean]),
        "gen_ms_from_eval": sum(1 for it in clean if it["id"] in gen_ms_map),
    }
    ph: dict[str, Any] = {}
    for p, rows in gated.items():
        ends = [max(r["submit_to_first_frame_ms"] + PACER_MS * r["p_full_frames"],
                    r["t_last_full_frame_ms"] + PACER_MS)
                for r in rows if r["p_full_frames"] >= 1 and r["t_last_full_frame_ms"] >= 0]
        ph[p] = {"n_syntheses": len(rows), "p_end_after_submit_ms": dist(ends),
                 "turns_with_this_phrase": sum(1 for it in clean if it.get("phrase") == p)}
    out["phrases"] = ph
    for case_name, case in cases.items():
        for mode in ("own_phrase", "frequency_weighted"):
            if mode == "frequency_weighted" and not weights:
                continue
            per = []
            for it in clean:
                tp = it.get("phrase") if mode == "own_phrase" else None
                if tp is not None and tp not in gated:
                    raise SystemExit(f"turn {it['id']} phrase is not in the gated syntheses")
                per.append(per_turn(tp, case, it))
            n = len(per)
            res = {k: round(sum(p[k] for p in per) / n, 4) for k in per[0]} if n else {}
            rng = random.Random(20261220)
            vals = [p["wait_ok_g"] for p in per]
            boots = [sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(2000)]
            res["wait_ok_g_bootstrap_95"] = [round(nearest_rank(boots, 0.025), 4), round(nearest_rank(boots, 0.975), 4)]
            res["turns_with_any_wait_ok_g"] = sum(1 for p in per if p["wait_ok_g"] > 0)
            out[f"{case_name}_{mode}"] = res
    out["predicted_wait_ok_share"] = out["central_own_phrase"]["wait_ok_g"]
    out["predicted_wait_ok_share_optimistic"] = out["optimistic_own_phrase"]["wait_ok_g"]
    return out


def pacer_main(a: argparse.Namespace) -> int:
    try:
        rows_all = [r for r in read_jsonl(a.pacer_run) if "text" in r and "k" in r]
    except (OSError, ValueError) as e:
        print(f"cannot read {a.pacer_run}: {e}", file=sys.stderr)
        return 1
    if not rows_all:
        print("no phrase_audio rows in --pacer-run", file=sys.stderr)
        return 1
    missing = [k for k in PACER_ROW_KEYS if k not in rows_all[0]]
    if missing:
        print(f"--pacer-run rows lack {missing} (contract §8.4a)", file=sys.stderr)
        return 1
    rows = [r for r in rows_all if r.get("synthesized") and r.get("result") == "Done"]
    excluded = [{"k": r["k"], "text": r["text"], "result": r.get("result"), "synthesized": r.get("synthesized")}
                for r in rows_all if not (r.get("synthesized") and r.get("result") == "Done")]
    by_text: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_text.setdefault(r["text"], []).append(r)
    gated = {t: rr for t, rr in by_text.items() if t not in DIAGNOSTIC_TEXTS}
    diag = {t: rr for t, rr in by_text.items() if t in DIAGNOSTIC_TEXTS}
    if not gated:
        print("no gated phrase in --pacer-run", file=sys.stderr)
        return 1
    weights: dict[str, float] = {}
    freq_info: dict[str, Any] = {}
    if a.phrase_counts:
        counts: dict[str, int] = {}
        for row in read_jsonl(a.phrase_counts):
            if "summary" in row:
                continue
            p = row.get("phrase") or ""
            if p:
                counts[p] = counts.get(p, 0) + 1
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
        weights = {p: float(c) for p, c in top}
        freq_info = {"accepted": sum(counts.values()), "distinct": len(counts),
                     "top20": [{"phrase": p, "count": c} for p, c in top],
                     "gated_texts_equal_top20": sorted(gated) == sorted(p for p, _ in top)}
    per_text = {t: pacer_text_stats(rr) | {"role": "diagnostic" if t in DIAGNOSTIC_TEXTS else "gated",
                                            "code_points": cp_len(t)} for t, rr in by_text.items()}
    gated_rows = [r for rr in gated.values() for r in rr]
    pooled_gated = pacer_text_stats(gated_rows)
    pooled_diag = pacer_text_stats([r for rr in diag.values() for r in rr]) if diag else None
    aud = [r["submit_to_first_audible_ms"] for r in gated_rows if r["first_audible_frame"] >= 0]
    p50 = nearest_rank(aud, 0.5)
    perceived = None if p50 is None else round(a.gen_p50_ms + p50, 3)
    gq3 = {
        "rule": "rev. 5: frame-cap rate <= 1 % and gen p50 + p50(submit -> send of the first audible frame) <= 450 ms",
        "n_syntheses": len(gated_rows), "texts": sorted(gated),
        "cap": pooled_gated["cap"], "cap_rate": pooled_gated["cap_rate"], "cap_rate_max": GQ3_CAP_RATE_MAX,
        "cap_ok": pooled_gated["cap_rate"] <= GQ3_CAP_RATE_MAX,
        "gen_p50_ms": a.gen_p50_ms, "submit_to_first_audible_p50_ms": p50,
        "submit_to_first_audible_median_ms": round(statistics.median(aud), 3) if aud else None,
        "no_audible_frame": len(gated_rows) - len(aud),
        "perceived_ms": perceived, "perceived_max_ms": GQ3_PERCEIVED_MAX_MS,
        "perceived_ok": perceived is not None and perceived <= GQ3_PERCEIVED_MAX_MS,
    }
    if weights:
        tot = sum(weights.get(t, 0.0) for t in gated)
        gq3["cap_rate_frequency_weighted"] = round(
            sum(weights.get(t, 0.0) / tot * per_text[t]["cap_rate"] for t in gated), 4) if tot else None
    top20_ok = True if not freq_info else bool(freq_info.get("gated_texts_equal_top20"))
    gq3["integrity_ok"] = (not excluded) and (gq3["no_audible_frame"] == 0) and top20_ok
    gq3["pass"] = gq3["cap_ok"] and gq3["perceived_ok"] and gq3["integrity_ok"]
    result: dict[str, Any] = {
        "inputs": {"pacer_run": str(a.pacer_run), "rows": len(rows_all), "rows_used": len(rows),
                   "rows_excluded": excluded, "texts": list(by_text), "diagnostic_texts": DIAGNOSTIC_TEXTS,
                   "gen_p50_ms": a.gen_p50_ms},
        "rules": {"audible": "on the sent frames: RMS >= max(100, 5% of the hop's loudest frame) (plan §6.1)",
                  "percentile": "nearest rank", "frame_ms": PACER_MS},
        "phrase_frequencies": freq_info,
        "per_text": per_text,
        "pooled_gated": pooled_gated,
        "pooled_diagnostic": pooled_diag,
        "g_q3": gq3,
    }
    rc = 0 if gq3["pass"] else 2
    if a.ttft:
        gen_map: dict[str, float] = {}
        if a.gen_ms_from:
            for row in read_jsonl(a.gen_ms_from):
                if "id" in row and row.get("gen_ms") is not None:
                    gen_map[row["id"]] = float(row["gen_ms"])
        result["coverage"] = pacer_coverage(gated, a.ttft, gen_map, a.gen_p50_ms, a.g_floor_ms, weights)
    result["exit_code"] = rc
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    summary: dict[str, Any] = {"g_q3": {k: gq3[k] for k in ("pass", "cap_rate", "perceived_ms", "gen_p50_ms",
                                                           "submit_to_first_audible_p50_ms", "n_syntheses")}}
    if a.ttft:
        c = result["coverage"]
        summary["coverage_recorded_only"] = {"predicted_wait_ok_share": c["predicted_wait_ok_share"],
                                             "optimistic": c["predicted_wait_ok_share_optimistic"],
                                             "clean_turns": c["clean_turns"]}
    summary["exit_code"] = rc
    print(json.dumps(summary, ensure_ascii=False))
    return rc


def main() -> int:
    ap = Parser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path, nargs="?")
    ap.add_argument("wav_dir", type=Path, nargs="?")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pacer-run", type=Path, help="step 5b: --speech-check phrase_audio rows (G-Q3 rev. 5)")
    ap.add_argument("--gen-p50-ms", type=float, default=30.7, help="step 4 idle gen_ms p50 (G-Q3 rev. 5 first term)")
    ap.add_argument("--ttft", type=Path)
    ap.add_argument("--gateway-tool")
    ap.add_argument("--silero")
    ap.add_argument("--g-floor-ms", type=float, default=300.0)
    ap.add_argument("--phrase-counts", type=Path)
    ap.add_argument("--gen-ms-from", type=Path)
    ap.add_argument("--gen-ms", type=float, default=30.7)
    ap.add_argument("--env-file", type=Path)
    ap.add_argument("--libs", default=os.path.expanduser("~/build/fork-snap/bin"))
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    if a.pacer_run is not None:
        if a.run is not None or a.wav_dir is not None or a.gateway_tool or a.silero or a.env_file:
            ap.error("--pacer-run takes no RUN.jsonl WAV_DIR and no Silero options")
        return pacer_main(a)
    if a.run is None or a.wav_dir is None:
        ap.error("RUN.jsonl and WAV_DIR are required without --pacer-run")
    if bool(a.gateway_tool) != bool(a.silero):
        ap.error("--gateway-tool and --silero go together")

    try:
        lines = [r for r in read_jsonl(a.run) if r.get("event") == "synth" and r.get("phase") == "test"]
    except (OSError, ValueError) as e:
        print(f"cannot read {a.run}: {e}", file=sys.stderr)
        return 1
    if not lines:
        print("no test syntheses in RUN.jsonl", file=sys.stderr)
        return 1
    for r in lines:
        path = a.wav_dir / Path(r["wav"]).name
        try:
            pcm = read_wav(path)
        except (OSError, ValueError, wave.Error) as e:
            print(f"cannot read {path}: {e}", file=sys.stderr)
            return 1
        r["_pcm"] = pcm
        r["bytes"] = int(pcm.size) * 2
        r["edge"] = edge_silence(pcm)
        if abs(r["edge"]["duration_ms"] / 1000.0 - r["audio_s"]) > 0.0015:
            print(f"{path}: WAV length {r['edge']['duration_ms']} ms != audio_s {r['audio_s']}", file=sys.stderr)
            return 1

    thresholds: dict[str, float] = {}
    silero_info: dict[str, Any] = {"run": False}
    if a.gateway_tool:
        prod = DEFAULT_SILERO_THRESHOLD
        source = "code default 0.5 (config.cpp:652): no --env-file"
        if a.env_file:
            prod = production_threshold(a.gateway_tool, a.libs, a.env_file)
            source = ("Settings::from_env with the deployment env file's ECHOBRIDGE_SILERO_THRESHOLD "
                      "(--voices-check config); the value is not recorded")
        thresholds = {"production": prod, "default_0_5": DEFAULT_SILERO_THRESHOLD}
        with tempfile.TemporaryDirectory(prefix="p4s5_vad_") as td:
            tmp = Path(td)

            def job(i_r: tuple[int, dict[str, Any]]) -> tuple[int, list[float]]:
                i, r = i_r
                return i, silero_probs(a.gateway_tool, a.silero, a.libs, r["_pcm"], tmp, f"s{i}")

            try:
                with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
                    for i, probs in ex.map(job, list(enumerate(lines))):
                        lines[i]["speech_windows"] = {lab: sum(1 for p in probs if p >= thr)
                                                      for lab, thr in thresholds.items()}
                        lines[i]["vad_windows"] = len(probs)
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                print(str(e), file=sys.stderr)
                return 1
        silero_info = {"run": True, "threshold_source": source, "min_windows": SILERO_MIN_WINDOWS,
                       "window_ms": 32, "resample": "scipy.signal.resample_poly 24k -> 16k (up 2, down 3)",
                       "production_equals_default": prod == DEFAULT_SILERO_THRESHOLD}

    by_text: dict[str, list[dict[str, Any]]] = {}
    for r in lines:
        by_text.setdefault(r["text"], []).append(r)
    gated = {t: rows for t, rows in by_text.items() if t not in DIAGNOSTIC_TEXTS}
    diag = {t: rows for t, rows in by_text.items() if t in DIAGNOSTIC_TEXTS}
    if not gated:
        print("no gated phrase in RUN.jsonl", file=sys.stderr)
        return 1

    # phrase frequencies (step 4 held-out): the gated set must be its top-20 accepted phrases
    weights: dict[str, float] = {}
    freq_info: dict[str, Any] = {}
    if a.phrase_counts:
        counts: dict[str, int] = {}
        n_lines = 0
        for row in read_jsonl(a.phrase_counts):
            if "summary" in row:
                continue
            n_lines += 1
            p = row.get("phrase") or ""
            if p:
                counts[p] = counts.get(p, 0) + 1
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
        weights = {p: float(c) for p, c in top}
        freq_info = {"lines": n_lines, "accepted": sum(counts.values()), "distinct": len(counts),
                     "top20": [{"phrase": p, "count": c} for p, c in top],
                     "gated_texts_equal_top20": sorted(gated) == sorted(p for p, _ in top)}

    per_text = {t: text_stats(rows, thresholds) for t, rows in by_text.items()}
    for t in per_text:
        per_text[t]["perceived_first_audio_pre_ms"] = perceived(per_text[t])
        per_text[t]["role"] = "diagnostic" if t in DIAGNOSTIC_TEXTS else "gated"
        per_text[t]["code_points"] = cp_len(t)
    pooled_gated = text_stats([r for rows in gated.values() for r in rows], thresholds)
    pooled_diag = text_stats([r for rows in diag.values() for r in rows], thresholds) if diag else None
    pooled_all = text_stats(lines, thresholds)

    gq3_perceived = perceived(pooled_gated)
    gq3 = {
        "cap_rate": pooled_gated["cap_rate"], "cap_rate_max": GQ3_CAP_RATE_MAX,
        "cap_ok": pooled_gated["cap_rate"] <= GQ3_CAP_RATE_MAX,
        "first_packet_p50_ms": pooled_gated["first_packet_ms"]["p50"],
        "lead_p50_ms": pooled_gated["lead_ms"]["p50"], "pacer_ms": PACER_MS,
        "perceived_pre_ms": gq3_perceived, "perceived_max_ms": GQ3_PERCEIVED_MAX_MS,
        "perceived_ok": gq3_perceived is not None and gq3_perceived <= GQ3_PERCEIVED_MAX_MS,
        "n_syntheses": pooled_gated["n"], "texts": sorted(gated),
    }
    if weights:
        tot = sum(weights.get(t, 0.0) for t in gated)
        gq3["cap_rate_frequency_weighted"] = round(
            sum(weights.get(t, 0.0) / tot * per_text[t]["cap_rate"] for t in gated), 4) if tot else None
    top20_ok = True if not freq_info else bool(freq_info.get("gated_texts_equal_top20"))
    gq3["integrity_ok"] = (not excluded) and (gq3["no_audible_frame"] == 0) and top20_ok
    gq3["pass"] = gq3["cap_ok"] and gq3["perceived_ok"] and gq3["integrity_ok"]

    result: dict[str, Any] = {
        "inputs": {"run": str(a.run), "wav_dir": str(a.wav_dir), "syntheses": len(lines),
                   "texts": list(by_text), "diagnostic_texts": DIAGNOSTIC_TEXTS},
        "rules": {"frame_ms": PACER_MS, "audible": "RMS >= max(100, 5% of the loudest 20 ms frame)",
                  "percentile": "nearest rank"},
        "silero": silero_info,
        "phrase_frequencies": freq_info,
        "per_text": per_text,
        "pooled_gated": pooled_gated,
        "pooled_diagnostic": pooled_diag,
        "pooled_all": pooled_all,
        "g_q3": gq3,
    }
    rc = 0 if gq3["pass"] else 2
    if a.ttft:
        gen_map: dict[str, float] = {}
        if a.gen_ms_from:
            for row in read_jsonl(a.gen_ms_from):
                if "id" in row and row.get("gen_ms") is not None:
                    gen_map[row["id"]] = float(row["gen_ms"])
        cov = coverage(gated, a.ttft, gen_map, a.gen_ms, a.g_floor_ms, weights)
        result["coverage"] = cov   # rev. 5 (D9, A25): recorded only, no exit 3
    result["exit_code"] = rc
    for r in lines:
        r.pop("_pcm", None)
    result["syntheses"] = [{k: r[k] for k in ("k", "text", "seed", "frames", "eos", "cap", "audio_s", "total_ms",
                                              "prefill_ms", "first_chunk_ms", "limit", "text_tokens", "bytes")}
                           | {"wav": Path(r["wav"]).name, "lead_ms": r["edge"]["lead_ms"],
                              "trail_ms": round(r["edge"]["trail_ms"], 3), "first_audible": r["edge"]["first_audible"],
                              "last_audible": r["edge"]["last_audible"], "audible_frames": r["edge"]["audible_frames"]}
                           | ({"speech_windows": r["speech_windows"]["production"],
                               "speech_windows_default_0_5": r["speech_windows"]["default_0_5"],
                               "vad_windows": r["vad_windows"]} if "speech_windows" in r else {})
                           for r in lines]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    summary = {"g_q3": {k: gq3[k] for k in ("pass", "cap_rate", "perceived_pre_ms", "first_packet_p50_ms",
                                              "lead_p50_ms", "n_syntheses")}}
    if a.ttft:
        c = result["coverage"]
        summary["coverage"] = {"predicted_wait_ok_share": c["predicted_wait_ok_share"],
                               "optimistic": c["predicted_wait_ok_share_optimistic"], "stop": c["stop"],
                               "clean_turns": c["clean_turns"]}
    summary["exit_code"] = rc
    print(json.dumps(summary, ensure_ascii=False))
    return rc


if __name__ == "__main__":
    sys.exit(main())
