#!/usr/bin/env python3
"""silero-vad 6.2.3 JIT weights -> F32 GGUF for the C++ gateway's Silero (PHASE9 phase 3 plan §3.3, §4.6.2).

Writes the 15 16 kHz tensors of silero_vad.jit's state_dict (the `_model.*` half; every `_model_8k.*` tensor is
dropped) as F32 to ~/models/echobridge/silero-vad-6.2.3-f32.gguf, the default of Settings::vad_gguf.

Why the JIT state_dict and not the package's silero_vad_16k.safetensors: the safetensors file is a different
model and reaches |dp| up to 0.56 against the gateway's silero_vad.onnx, while the JIT weights in F32 with the
carried 64-sample context match ONNX to <= 4.65e-6 (plan §1 Silero bullet).  Template: the scratchpad's
silero_parity_jit.py (kept in var/bench/phase9/p3_scaffold/silero_scratch/), whose _map named the same tensors.

Tensor names are the JIT keys without the "_model." prefix; numpy shapes are written as-is, so a PyTorch
(Cout, Cin, K) conv weight reads in ggml as ne = [K, Cin, Cout], row-major in the PyTorch shape.  vad.cpp
(plain C++ loops, plan R3) checks those ne and reads the data in that (Cout, Cin, K) layout.

The script reads the file back and checks every tensor is F32 and bit-equal to the state_dict.  Parity with the
gateway's silero_vad.onnx is gate V1 of scripts/vad_parity.py, not part of this script.

Run:  ~/.venvs/echobridge/bin/python scripts/silero_vad_to_gguf.py [--out PATH] [--jit PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

GGUF_PY = Path(os.path.expanduser("~/src/llama.cpp/gguf-py"))
DEFAULT_OUT = Path(os.path.expanduser("~/models/echobridge/silero-vad-6.2.3-f32.gguf"))

# name in the GGUF (= JIT key minus "_model."), expected PyTorch shape
TENSORS: list[tuple[str, tuple[int, ...]]] = [
    ("stft.forward_basis_buffer", (258, 1, 256)),
    ("encoder.0.reparam_conv.weight", (128, 129, 3)),
    ("encoder.0.reparam_conv.bias", (128,)),
    ("encoder.1.reparam_conv.weight", (64, 128, 3)),
    ("encoder.1.reparam_conv.bias", (64,)),
    ("encoder.2.reparam_conv.weight", (64, 64, 3)),
    ("encoder.2.reparam_conv.bias", (64,)),
    ("encoder.3.reparam_conv.weight", (128, 64, 3)),
    ("encoder.3.reparam_conv.bias", (128,)),
    ("decoder.rnn.weight_ih", (512, 128)),
    ("decoder.rnn.weight_hh", (512, 128)),
    ("decoder.rnn.bias_ih", (512,)),
    ("decoder.rnn.bias_hh", (512,)),
    ("decoder.decoder.2.weight", (1, 128, 1)),
    ("decoder.decoder.2.bias", (1,)),
]


def default_jit() -> Path:
    from importlib import resources

    return Path(str(resources.files("silero_vad.data").joinpath("silero_vad.jit")))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jit", type=Path, default=None, help="silero_vad.jit (default: the installed package's)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    import importlib.metadata as md

    import torch

    torch.set_num_threads(1)
    version = md.version("silero-vad")
    if version != "6.2.3":
        # the GGUF name and the parity gates are for 6.2.3; another release may change the network
        print(f"silero-vad {version} installed, expected 6.2.3", file=sys.stderr)
        return 1
    jit = args.jit or default_jit()
    model = torch.jit.load(str(jit), map_location="cpu")
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}

    keys16 = sorted(k for k in sd if k.startswith("_model."))
    want = sorted("_model." + n for n, _ in TENSORS)
    if keys16 != want:
        print(f"unexpected 16 kHz keys: {sorted(set(keys16) ^ set(want))}", file=sys.stderr)
        return 1
    dropped = sorted(k for k in sd if not k.startswith("_model."))
    if any("_8k" not in k for k in dropped):
        print(f"unexpected non-16 kHz keys: {[k for k in dropped if '_8k' not in k]}", file=sys.stderr)
        return 1

    sys.path.insert(0, str(GGUF_PY))
    import gguf

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    w = gguf.GGUFWriter(str(tmp), arch="silero-vad")
    w.add_name("silero-vad 6.2.3 (16 kHz, JIT state_dict, F32)")
    w.add_string("silero_vad.version", version)
    w.add_string("silero_vad.source", jit.name)
    w.add_string("silero_vad.source_sha256", sha256_file(jit))
    w.add_uint32("silero_vad.sample_rate", 16000)
    w.add_uint32("silero_vad.window", 512)
    w.add_uint32("silero_vad.context", 64)
    w.add_uint32("silero_vad.hop", 128)
    for name, shape in TENSORS:
        a = np.ascontiguousarray(sd["_model." + name].astype(np.float32))
        if a.shape != shape:
            print(f"{name}: shape {a.shape}, expected {shape}", file=sys.stderr)
            return 1
        w.add_tensor(name, a, raw_dtype=gguf.GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(tmp, args.out)

    # read back: 15 tensors, all F32, values identical to the state_dict
    r = gguf.GGUFReader(str(args.out))
    got = {t.name: t for t in r.tensors}
    assert len(got) == len(TENSORS), len(got)
    for name, shape in TENSORS:
        t = got[name]
        assert t.tensor_type == gguf.GGMLQuantizationType.F32, (name, t.tensor_type)
        a = np.asarray(t.data).reshape(shape)
        assert np.array_equal(a, sd["_model." + name]), name
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes): {len(TENSORS)} tensors F32, "
          f"dropped {len(dropped)} _8k tensors; source {jit} sha256 {sha256_file(jit)[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
