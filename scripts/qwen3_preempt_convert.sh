#!/usr/bin/env bash
# Convert Qwen3-0.6B (pre-emptive phrase model) to GGUF Q4_K_M using flufy3d/llama.cpp.
# Existing output files are kept.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
PY="${PYTHON:-python3}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/src/llama.cpp}"
SRC="${SRC:-$HOME/.cache/echobridge/models/Qwen3-0.6B}"
OUT="${OUT:-$HOME/models/echobridge}"
QUANTIZE="${QUANTIZE:-$LLAMA_CPP_DIR/build/bin/llama-quantize}"

[ -s "$SRC/model.safetensors" ] || { echo "missing HF model dir: $SRC (override with SRC=...)" >&2; exit 1; }
mkdir -p "$OUT"
cd "$LLAMA_CPP_DIR"
export PYTHONPATH="$PWD/gguf-py"

conv() {
    local label=$1 out=$2; shift 2
    if [ -s "$out" ]; then echo "$label: keep $out"; return; fi
    "$PY" convert_hf_to_gguf.py "$SRC" "$@" --outfile "$out.part"
    mv "$out.part" "$out"
}

conv "bf16" "$OUT/qwen3-0.6b-bf16.gguf" --outtype bf16
Q4="$OUT/qwen3-0.6b-q4_k_m.gguf"
if [ -s "$Q4" ]; then
    echo "q4_k_m: keep $Q4"
else
    "$QUANTIZE" "$OUT/qwen3-0.6b-bf16.gguf" "$Q4.part" Q4_K_M
    mv "$Q4.part" "$Q4"
fi
ls -la "$OUT"/qwen3-0.6b-*.gguf
