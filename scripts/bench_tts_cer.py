#!/usr/bin/env python3
"""Intelligibility of synthesized speech: transcribe TTS output and score the CER.

Each ``t{text}_r{run}.wav`` in ``--wav-dir`` is sent to an OpenAI-compatible
``/v1/audio/transcriptions`` endpoint and compared with the text it was made
from (the 5 bench texts by default, same order as the TTS benches).  Both
sides are normalized: punctuation and spaces removed, Arabic digits kept as
written.  A text with digits also has its spoken form (``SPOKEN``); a file is
scored against whichever form is closer, so numbers read back in Chinese
numerals are not counted as errors while misread numbers still are.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import httpx

TEXTS = [
    "你好呀，我在呢。",
    "今天也要开开心心的呀。",
    "现在是晚上十一点，该准备休息啦。",
    "我看看哦，这个大概是一个蓝色的杯子。",
    "23 乘以 47 等于 1081。",
]

SPOKEN = {4: "二十三乘以四十七等于一千零八十一。"}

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


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--wav-dir", required=True)
    p.add_argument("--url", default="http://127.0.0.1:18801")
    p.add_argument("--model", default="qwen3-asr")
    p.add_argument("--out", default="")
    args = p.parse_args()

    rows = []
    errs = refs = 0
    with httpx.Client(timeout=60) as client:
        for wav in sorted(Path(args.wav_dir).glob("t*_r*.wav")):
            m = re.match(r"t(\d+)_r(\d+)\.wav$", wav.name)
            if not m or int(m.group(1)) >= len(TEXTS):
                continue
            ti = int(m.group(1))
            refs_t = [TEXTS[ti]] + ([SPOKEN[ti]] if ti in SPOKEN else [])
            r = client.post(
                args.url + "/v1/audio/transcriptions",
                files={"file": (wav.name, wav.read_bytes(), "audio/wav")},
                data={"model": args.model, "language": "zh", "response_format": "json"},
            )
            r.raise_for_status()
            hyp = r.json().get("text", "")
            e, ref = min((edit_distance(norm(t), norm(hyp)), t) for t in refs_t)
            errs += e
            refs += len(norm(ref))
            rows.append({"wav": wav.name, "ref": ref, "hyp": hyp, "errors": e, "cer": round(e / max(1, len(norm(ref))), 4)})
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    if not rows:
        print("no t*_r*.wav files", file=sys.stderr)
        return 1
    summary = {
        "files": len(rows),
        "cer_total": round(errs / max(1, refs), 4),
        "cer_median": round(statistics.median(r["cer"] for r in rows), 4),
        "files_with_errors": sum(1 for r in rows if r["errors"]),
    }
    print(json.dumps(summary), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"rows": rows, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
