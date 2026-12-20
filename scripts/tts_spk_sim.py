"""Speaker similarity of synthesized clips to the cloned voice (objective proxy for the A/B listening test).

A speaker-verification x-vector (``microsoft/wavlm-base-plus-sv``, trained on VoxCeleb, 16 kHz) of
every ``t*_r*.wav`` in each ``--dir`` is compared (cosine) with the x-vector of the voice's
reference clip.  ``--control`` clips (other voices, other people) are scored the same way: the
metric is only meaningful when they score clearly lower than the synthesized clips.  The model
card's same-speaker threshold is 0.86.

The Qwen3-TTS speaker encoder is not used: it scores other voices of the registry 0.99+ against
this one (docs/PHASE9.md §2.3), so it cannot tell voices apart.

    python scripts/tts_spk_sim.py --dir var/bench/phase9/vllm_omni_wavs --dir OURS_DIR \\
        --control ~/.cache/echobridge/voices/mingyue/candidate_1.wav
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import wave

import numpy as np

MODEL = "microsoft/wavlm-base-plus-sv"


def read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            raise SystemExit(f"{path}: expected 16-bit PCM")
        sr = w.getframerate()
        ch = w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data, sr


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dir", action="append", required=True, help="directory of t*_r*.wav clips (repeatable)")
    p.add_argument("--ref", default=os.path.expanduser("~/.cache/echobridge/voices/mingyue/candidate_3.wav"),
                   help="reference clip of the cloned voice (mingyue_v1)")
    p.add_argument("--control", action="append", default=[], help="clip of another speaker (repeatable)")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--out")
    args = p.parse_args()

    import librosa
    import torch
    from transformers import AutoFeatureExtractor, WavLMForXVector

    fe = AutoFeatureExtractor.from_pretrained(args.model)
    model = WavLMForXVector.from_pretrained(args.model).eval()

    def emb(path: str) -> np.ndarray:
        x, sr = read_wav(path)
        if sr != 16000:
            x = librosa.resample(x, orig_sr=sr, target_sr=16000)
        inputs = fe(x, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            e = model(**inputs).embeddings[0]
        return torch.nn.functional.normalize(e, dim=-1).numpy()

    ref = emb(args.ref)
    result: dict = {"model": args.model, "ref": args.ref, "controls": {}, "dirs": {}}
    for c in args.control:
        result["controls"][c] = round(float(np.dot(emb(c), ref)), 4)
        print(json.dumps({"control": c, "cos": result["controls"][c]}, ensure_ascii=False))
    for d in args.dir:
        rows = [{"wav": os.path.basename(f), "cos": round(float(np.dot(emb(f), ref)), 4)}
                for f in sorted(glob.glob(f"{d}/t*_r*.wav"))]
        if not rows:
            raise SystemExit(f"{d}: no t*_r*.wav")
        c = np.array([r["cos"] for r in rows])
        result["dirs"][d] = {"files": len(rows), "cos_mean": round(float(c.mean()), 4),
                             "cos_min": round(float(c.min()), 4), "cos_p50": round(float(np.median(c)), 4),
                             "rows": rows}
        print(json.dumps({"dir": d, **{k: v for k, v in result["dirs"][d].items() if k != "rows"}},
                         ensure_ascii=False))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
