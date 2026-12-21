#!/usr/bin/env python3
"""ASR accuracy on real recordings: CER of an ASR engine on a fixed set of FLEURS Mandarin utterances.

``prepare`` picks the evaluation set once from the FLEURS ``cmn_hans_cn`` test split
(human read speech, CC-BY-4.0): one recording per sentence, no Latin letters or
digits in the reference (their written form is a formatting choice, not a
recognition error), 2-20 s, then the first ``--n`` by file name (the names are
random ids, so this is a spread over speakers).  It writes 16 kHz mono WAVs and
``manifest.jsonl`` under ``--out`` (keep it out of git: ``var/``).

``score`` evaluates hypotheses from ``--hyp`` (JSON lines ``{"id", "text"}`` written by
``echobridge-asr-bench``) or an OpenAI-compatible ``--url`` endpoint, and reports CER
with punctuation and whitespace removed on both sides.

    python scripts/asr_cer.py prepare --tsv FLEURS/test.tsv --tar FLEURS/audio/test.tar.gz --out var/asr_eval/fleurs_cmn
    python scripts/asr_cer.py score --manifest var/asr_eval/fleurs_cmn/manifest.jsonl --hyp hyps.jsonl --out r.json
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import statistics
import sys
import tarfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

_DROP = re.compile(r"[\s\u3000-\u303f\uff00-\uff0f\uff1a-\uff20\uff3b-\uff40\uff5b-\uff65!-/:-@\[-`{-~]")


def norm(s: str) -> str:
    return _DROP.sub("", s).lower()


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]

_LATIN_DIGIT = re.compile(r"[0-9A-Za-z\uff10-\uff19\uff21-\uff3a\uff41-\uff5a]")


def prepare(args: argparse.Namespace) -> int:
    import librosa

    rows = []
    seen = set()
    with open(args.tsv, encoding="utf-8") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            sid, fname, raw, n = c[0], c[1], c[2], int(c[5])
            dur = n / 16000
            if sid in seen or _LATIN_DIGIT.search(raw) or not 2.0 <= dur <= 20.0:
                continue
            seen.add(sid)
            rows.append({"id": fname[:-4], "sentence_id": sid, "file": fname, "ref": raw, "dur_s": round(dur, 2)})
    rows.sort(key=lambda r: r["file"])
    rows = rows[: args.n]
    want = {"test/" + r["file"]: r for r in rows}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.tar, "r:gz") as tar:
        for m in tar:
            r = want.get(m.name)
            if r is None:
                continue
            x, sr = librosa.load(io.BytesIO(tar.extractfile(m).read()), sr=16000, mono=True)
            pcm = (np.clip(x, -1.0, 1.0) * 32767).astype("<i2")
            with wave.open(str(out / f"{r['id']}.wav"), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(pcm.tobytes())
            r["wav"] = f"{r['id']}.wav"
    missing = [r["file"] for r in rows if "wav" not in r]
    if missing:
        raise SystemExit(f"not in the tar: {missing[:5]}")
    with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    total = sum(r["dur_s"] for r in rows)
    print(json.dumps({"utterances": len(rows), "audio_s": round(total, 1),
                      "ref_chars": sum(len(norm(r["ref"])) for r in rows)}))
    return 0


def tts_load(stop: threading.Event, url: str) -> None:
    import httpx

    voice = Path.home() / ".cache/echobridge/voices/mingyue"
    ref_b64 = "data:audio/wav;base64," + base64.b64encode((voice / "reference.wav").read_bytes()).decode()
    ref_text = (voice / "reference.txt").read_text(encoding="utf-8").strip()
    text = "今天天气很好，我们一起去公园散步吧，路上可以看看花，听听鸟叫，再买一杯热乎乎的奶茶，慢慢走回家。"
    with httpx.Client(timeout=120) as c:
        while not stop.is_set():
            try:
                with c.stream("POST", url + "/v1/audio/speech", json={
                        "input": text, "task_type": "Base", "language": "Chinese", "response_format": "pcm",
                        "stream": True, "stream_format": "audio", "ref_audio": ref_b64, "ref_text": ref_text},
                        headers={"Authorization": "Bearer EMPTY"}) as r:
                    for _ in r.iter_bytes():
                        if stop.is_set():
                            break
            except httpx.HTTPError:
                time.sleep(0.5)


def score(args: argparse.Namespace) -> int:
    man = Path(args.manifest)
    rows = [json.loads(line) for line in man.read_text(encoding="utf-8").splitlines() if line.strip()]
    hyps: dict[str, str] = {}
    lat: dict[str, float] = {}
    if args.hyp:
        for line in Path(args.hyp).read_text(encoding="utf-8").splitlines():
            if line.strip():
                j = json.loads(line)
                hyps[j["id"]] = j.get("text", "")
                if "ms" in j:
                    lat[j["id"]] = float(j["ms"])
    else:
        import httpx

        stop = threading.Event()
        th = None
        if args.tts_load:
            th = threading.Thread(target=tts_load, args=(stop, args.tts_load), daemon=True)
            th.start()
            time.sleep(2.0)
        try:
            with httpx.Client(timeout=120) as c:
                for r in rows:
                    data = (man.parent / r["wav"]).read_bytes()
                    t0 = time.perf_counter()
                    resp = c.post(args.url + "/v1/audio/transcriptions",
                                  files={"file": (r["wav"], data, "audio/wav")},
                                  data={"model": args.model, "language": "zh", "response_format": "json",
                                        "temperature": "0"})
                    lat[r["id"]] = (time.perf_counter() - t0) * 1000
                    resp.raise_for_status()
                    hyps[r["id"]] = resp.json().get("text", "")
        finally:
            stop.set()
            if th:
                th.join(timeout=30)
    out_rows = []
    errs = chars = 0
    for r in rows:
        if r["id"] not in hyps:
            raise SystemExit(f"no hypothesis for {r['id']}")
        ref, hyp = norm(r["ref"]), norm(hyps[r["id"]])
        e = edit_distance(ref, hyp)
        errs += e
        chars += len(ref)
        out_rows.append({"id": r["id"], "dur_s": r["dur_s"], "ref": r["ref"], "hyp": hyps[r["id"]], "errors": e,
                         "cer": round(e / max(1, len(ref)), 4), **({"ms": round(lat[r["id"]], 1)} if r["id"] in lat else {})})
    summary = {"utterances": len(rows), "ref_chars": chars, "errors": errs, "cer": round(errs / max(1, chars), 4),
               "utterances_with_errors": sum(1 for r in out_rows if r["errors"]),
               "tts_load": bool(args.tts_load)}
    if lat:
        v = sorted(lat.values())
        summary["ms_p50"] = round(statistics.median(v), 1)
        summary["ms_max"] = round(v[-1], 1)
    print(json.dumps(summary, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "rows": out_rows}, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("--tsv", required=True)
    pp.add_argument("--tar", required=True)
    pp.add_argument("--out", required=True)
    pp.add_argument("--n", type=int, default=100)
    ps = sub.add_parser("score")
    ps.add_argument("--manifest", required=True)
    g = ps.add_mutually_exclusive_group(required=True)
    g.add_argument("--url")
    g.add_argument("--hyp")
    ps.add_argument("--model", default="qwen3-asr")
    ps.add_argument("--tts-load", help="vLLM-Omni TTS URL to keep streaming while --url transcribes")
    ps.add_argument("--out")
    args = p.parse_args()
    return prepare(args) if args.cmd == "prepare" else score(args)


if __name__ == "__main__":
    raise SystemExit(main())
