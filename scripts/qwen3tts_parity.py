"""Compare llama.cpp Qwen3-TTS codec tokens with the HF reference dumps.

Inputs:

- ``--ref DIR``: npz files from ``scripts/qwen3tts_hf_ref.py`` (one per text), or
  ``--ref-codes FILE``: the codes of another run, e.g. the fused path against the unfused one
- ``--codes FILE``: JSON lines from ``echobridge-tts-bench --greedy --codes-out``

For each text it reports how many leading frames match bit-for-bit, where the
first mismatch is (frame, codebook), and for a codebook-0 mismatch the HF
top-1/top-2 margin at that step: a margin far below the quantization noise
means a near-tie flipped, not a pipeline bug.  Exit status 1 if any text
mismatches in its first ``--min-prefix`` frames.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np


def read_wav16(path: str) -> np.ndarray:
    import wave

    with wave.open(path, "rb") as w:
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype="<i2").astype(np.float64) / 32767.0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ref", help="directory of HF npz dumps")
    p.add_argument("--ref-codes", help="instead of --ref: codes JSON lines of another run (e.g. the unfused path)")
    p.add_argument("--codes", required=True)
    p.add_argument("--min-prefix", type=int, default=0)
    args = p.parse_args()

    if bool(args.ref) == bool(args.ref_codes):
        p.error("give one of --ref and --ref-codes")
    refs = {}
    if args.ref_codes:
        for line in open(args.ref_codes, encoding="utf-8"):
            j = json.loads(line)
            if j["text"] not in refs:
                codes = np.asarray(j["codes"], dtype=np.int64).reshape(-1, 16)
                refs[j["text"]] = (args.ref_codes, {"codes": codes, "wav": np.zeros(0)})
    for path in sorted(glob.glob(f"{args.ref}/*.npz")) if args.ref else []:
        d = np.load(path)
        refs[str(d["text"])] = (path, d)

    rows = []
    bad = False
    seen = set()
    for line in open(args.codes, encoding="utf-8"):
        j = json.loads(line)
        if j["text"] in seen:
            continue
        seen.add(j["text"])
        if j["text"] not in refs:
            print(f"no reference for {j['text']!r}", file=sys.stderr)
            continue
        path, d = refs[j["text"]]
        ours = np.asarray(j["codes"], dtype=np.int64).reshape(-1, 16)
        hf = d["codes"].astype(np.int64)
        n = min(len(ours), len(hf))
        same = 0
        first = None
        for f in range(n):
            diff = np.nonzero(ours[f] != hf[f])[0]
            if len(diff):
                first = (f, int(diff[0]))
                break
            same += 1
        row = {
            "text": j["text"],
            "frames_ours": int(len(ours)),
            "frames_hf": int(len(hf)),
            "matching_prefix": same,
            "identical": first is None and len(ours) == len(hf),
        }
        if first is not None:
            f, cb = first
            row["first_mismatch"] = {"frame": f, "codebook": cb, "ours": int(ours[f, cb]), "hf": int(hf[f, cb])}
            if cb == 0 and "talker_logits" in d and f < len(d["talker_logits"]):
                lg = d["talker_logits"][f].astype(np.float64)
                top = np.sort(lg)[::-1]
                row["first_mismatch"]["hf_top1_top2_margin"] = round(float(top[0] - top[1]), 6)
            elif cb > 0 and "cp_logits" in d and f < len(d["cp_logits"]):
                lg = d["cp_logits"][f, cb - 1].astype(np.float64)
                top = np.sort(lg)[::-1]
                row["first_mismatch"]["hf_top1_top2_margin"] = round(float(top[0] - top[1]), 6)
        # the decoder is causal: audio of the frames before the first mismatch must agree
        if j.get("wav") and os.path.exists(j["wav"]) and len(d["wav"]) and same > 0:
            ours_wav = read_wav16(j["wav"])
            k = min(same * 1920, len(ours_wav), len(d["wav"]))
            ref = d["wav"][:k].astype(np.float64)
            err = ours_wav[:k] - ref
            row["wav_prefix_s"] = round(k / 24000, 2)
            row["wav_prefix_snr_db"] = round(10 * np.log10(np.sum(ref**2) / max(np.sum(err**2), 1e-20)), 1)
            row["wav_prefix_max_abs"] = round(float(np.max(np.abs(err))), 4)
        if same < min(args.min_prefix, n) or (args.min_prefix and first is not None and same < args.min_prefix):
            bad = True
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    total = sum(r["matching_prefix"] for r in rows)
    frames = sum(min(r["frames_ours"], r["frames_hf"]) for r in rows)
    print(json.dumps({"texts": len(rows), "identical": sum(r["identical"] for r in rows),
                      "matching_frames": total, "compared_frames": frames}))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
