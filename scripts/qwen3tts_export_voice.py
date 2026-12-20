#!/usr/bin/env python3
"""Export a stored Qwen3-TTS voice prompt (``prompt.pt``) as an echobridge-voice/1 file.

The C++ engine reads voices as JSON: the reference transcript, the speaker
embedding and the reference codec codes (see engine/src/tts.h).  Voices that
were registered by the Python service are stored as a pickled qwen_tts prompt
item; this converts one without re-encoding the clip, so the engine sees the
exact codes the Python service used.

``--ref-audio`` stores the sha256 of the reference WAV the prompt was made
from.  The C++ gateway uses a stored voice file only when that hash matches the
voice's current ref_audio (phase 3 plan §4.11.2): codes made from another clip
would clone the wrong voice.  Without it the gateway ignores the file and
encodes the clip itself.

    ~/.venvs/echobridge/bin/python scripts/qwen3tts_export_voice.py \\
        --prompt ~/.cache/echobridge/voices/mingyue/prompt.pt --id mingyue_v1 \\
        --ref-audio ~/.cache/echobridge/voices/mingyue/candidate_3.wav \\
        --out ~/.cache/echobridge/voices/mingyue/mingyue_v1.voice.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--prompt", required=True, help="prompt.pt written by the Python TTS service")
    p.add_argument("--id", required=True, help="voice id stored in the file")
    p.add_argument("--ref-audio", help="the WAV the prompt was made from; its sha256 goes into the file")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from echobridge._qwen_compat import ensure_torchaudio_stub

    ensure_torchaudio_stub()
    import torch

    items = torch.load(Path(args.prompt).expanduser(), map_location="cpu", weights_only=False)
    item = items[0]
    if not getattr(item, "icl_mode", True) or getattr(item, "x_vector_only_mode", False):
        print("the prompt has no reference codes (x-vector only)", file=sys.stderr)
        return 1
    codes = item.ref_code.to(torch.int64).cpu()
    spk = item.ref_spk_embedding.to(torch.float32).cpu()
    if codes.ndim != 2 or spk.ndim != 1:
        print(f"unexpected shapes: ref_code {tuple(codes.shape)}, spk {tuple(spk.shape)}", file=sys.stderr)
        return 1
    voice = {
        "format": "echobridge-voice/1",
        "id": args.id,
        "ref_text": (item.ref_text or "").strip(),
        "n_codebooks": int(codes.shape[1]),
        "spk": [float(x) for x in spk.tolist()],
        "ref_codes": codes.tolist(),
    }
    if args.ref_audio:
        voice["ref_audio_sha256"] = hashlib.sha256(Path(args.ref_audio).expanduser().read_bytes()).hexdigest()
    else:
        print("no --ref-audio: the C++ gateway will ignore this file and encode the clip", file=sys.stderr)
    out = Path(args.out).expanduser()
    out.write_bytes((json.dumps(voice, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"{out}: {codes.shape[0]} frames x {codes.shape[1]} codebooks, spk {spk.shape[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
