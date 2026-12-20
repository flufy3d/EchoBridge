"""Objective pop / dropout check of a TTS soak (``echobridge-tts-bench --soak S --out-dir DIR``).

Inputs (from the soak): ``DIR/soak.wav`` (24 kHz s16 mono, the streamed chunks back to
back) and ``DIR/soak_bounds.txt`` (the sample index where each streamed chunk starts).

A pop at a chunk boundary is a discontinuity that speech does not produce.  Raw sample
steps cannot show it (voiced speech at 24 kHz has steps of 0.1-0.2 on its own), so the
score uses the residual of an order-16 linear predictor fitted on b±50 ms without the
samples next to b:

    max |residual| over b-2..b+2  /  p99.9 of |residual| over the rest of b±50 ms

and a boundary counts as a discontinuity when the score is above ``--factor`` and the
residual is above ``--floor`` (full scale 1.0).  Calibration (vLLM-Omni output, 45 s): 5000 positions
in real speech score at most 1.35 (p99.9 1.16), chunk boundaries at most 0.83, and a 0.2
step injected at a boundary inside loud speech scores 3.4; hence the default factor 2.  The same score at random positions that are not
boundaries is the control: speech itself has fast transients, so only a boundary rate
clearly above the control rate points at the chunking.

Also reported: clipped samples (|x| >= 0.999), and runs of digital silence (|x| < 2/32768)
longer than ``--gap-ms`` that start or end inside speech (louder than -40 dBFS in the
20 ms next to them), i.e. dropouts rather than pauses.

Exit status 1 if any boundary is a discontinuity, or any sample clips, or any dropout.
"""

from __future__ import annotations

import argparse
import json
import wave

import numpy as np


def read_wav16(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise SystemExit(f"{path}: expected 16-bit mono")
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype="<i2").astype(np.float64) / 32768.0, sr


ORDER = 16


def scores(x: np.ndarray, pos: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray]:
    """Linear-prediction residual at each position and its ratio to the residual around it.

    An order-16 predictor is fitted on pos±win with the rows near pos left out, so a step at
    pos is not fitted away; speech is predicted well, a step leaves an impulse in the residual.
    Returns the largest |residual| over pos-2..pos+2 and its ratio to the p99.9 of |residual|
    over the rest of the window.
    """
    steps = np.zeros(len(pos))
    ratio = np.zeros(len(pos))
    for k, b in enumerate(pos):
        lo, hi = b - win, b + win
        if lo - ORDER < 0 or hi > len(x):
            continue
        idx = np.arange(lo, hi)
        lags = np.stack([x[idx - j] for j in range(1, ORDER + 1)], axis=1)
        target = x[idx]
        fit = np.abs(idx - b) > ORDER + 3
        coef, *_ = np.linalg.lstsq(lags[fit], target[fit], rcond=None)
        res = np.abs(target - lags @ coef)
        at = np.abs(idx - b) <= 2
        ref = float(np.percentile(res[~at & (np.abs(idx - b) > ORDER + 3)], 99.9))
        steps[k] = float(np.max(res[at]))
        ratio[k] = steps[k] / max(ref, 1e-6)
    return steps, ratio


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("dir", help="soak output dir with soak.wav and soak_bounds.txt")
    p.add_argument("--factor", type=float, default=2.0)
    p.add_argument("--floor", type=float, default=0.02)
    p.add_argument("--gap-ms", type=float, default=10.0)
    p.add_argument("--controls", type=int, default=5000)
    p.add_argument("--out", help="write the JSON summary here too")
    args = p.parse_args()

    x, sr = read_wav16(f"{args.dir}/soak.wav")
    bounds = np.loadtxt(f"{args.dir}/soak_bounds.txt", dtype=np.int64, ndmin=1)
    bounds = bounds[(bounds > 0) & (bounds < len(x))]
    win = int(0.05 * sr)

    b_steps, b_ratio = scores(x, bounds, win)
    b_bad = (b_ratio > args.factor) & (b_steps > args.floor)

    rng = np.random.default_rng(0)
    near = np.zeros(len(x), dtype=bool)
    for b in bounds:
        near[max(0, b - win):b + win] = True
    cand = np.flatnonzero(~near[win:len(x) - win]) + win
    ctrl = rng.choice(cand, size=min(args.controls, len(cand)), replace=False) if len(cand) else np.zeros(0, np.int64)
    c_steps, c_ratio = scores(x, ctrl, win)
    c_bad = (c_ratio > args.factor) & (c_steps > args.floor)

    clipped = int(np.sum(np.abs(x) >= 0.999))

    # digital silence runs inside speech
    silent = np.abs(x) < 2.0 / 32768.0
    edges = np.diff(np.concatenate([[0], silent.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    min_len = int(args.gap_ms / 1000.0 * sr)
    ctx = int(0.02 * sr)
    dropouts = []
    for s, e in zip(starts, ends):
        if e - s < min_len:
            continue
        before = x[max(0, s - ctx):s]
        after = x[e:e + ctx]
        loud = lambda seg: len(seg) > 0 and 20 * np.log10(np.sqrt(np.mean(seg**2)) + 1e-12) > -40.0
        if loud(before) and loud(after):
            dropouts.append({"at_s": round(s / sr, 3), "ms": round(1000 * (e - s) / sr, 1)})

    worst = np.argsort(-b_ratio)[:5]
    summary = {
        "audio_s": round(len(x) / sr, 1),
        "boundaries": int(len(bounds)),
        "boundary_discontinuities": int(np.sum(b_bad)),
        "boundary_rate": round(float(np.mean(b_bad)) if len(bounds) else 0.0, 4),
        "control_positions": int(len(ctrl)),
        "control_rate": round(float(np.mean(c_bad)) if len(ctrl) else 0.0, 4),
        "boundary_ratio_p50": round(float(np.median(b_ratio)), 3) if len(bounds) else None,
        "control_ratio_p50": round(float(np.median(c_ratio)), 3) if len(ctrl) else None,
        "control_ratio_p99_9": round(float(np.percentile(c_ratio, 99.9)), 3) if len(ctrl) else None,
        "control_ratio_max": round(float(np.max(c_ratio)), 3) if len(ctrl) else None,
        "worst_boundaries": [{"at_s": round(int(bounds[i]) / sr, 3), "ratio": round(float(b_ratio[i]), 2),
                              "step": round(float(b_steps[i]), 4)} for i in worst],
        "clipped_samples": clipped,
        "dropouts": dropouts,
        "factor": args.factor,
        "floor": args.floor,
    }
    print(json.dumps(summary, ensure_ascii=False))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
    return 1 if (np.any(b_bad) or clipped or dropouts) else 0


if __name__ == "__main__":
    raise SystemExit(main())
