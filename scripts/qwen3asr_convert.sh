#!/usr/bin/env bash
# Convert Qwen3-ASR-0.6B (HF safetensors) to GGUF (text Q8_0 + mmproj Q8_0) using flufy3d/llama.cpp.
# Existing output files are kept.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
PY="${PYTHON:-python3}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/src/llama.cpp}"
SRC="${SRC:-$HOME/.cache/echobridge/models/Qwen3-ASR-0.6B}"
OUT="${OUT:-$HOME/models/echobridge}"
QUANTIZE="${QUANTIZE:-$LLAMA_CPP_DIR/build/bin/llama-quantize}"

mkdir -p "$OUT"
cd "$LLAMA_CPP_DIR"
export PYTHONPATH="$PWD/gguf-py"

conv() {
    local label=$1 out=$2; shift 2
    if [ -s "$out" ]; then echo "$label: keep $out"; return; fi
    "$PY" convert_hf_to_gguf.py "$SRC" "$@" --outfile "$out.part"
    mv "$out.part" "$out"
}

conv "text bf16"  "$OUT/qwen3asr-0.6b-text-bf16.gguf"   --outtype bf16
conv "mmproj q8"  "$OUT/qwen3asr-0.6b-mmproj-q8_0.gguf" --mmproj --outtype q8_0
if [ -s "$OUT/qwen3asr-0.6b-text-q8_0.gguf" ]; then
    echo "text q8: keep $OUT/qwen3asr-0.6b-text-q8_0.gguf"
else
    "$QUANTIZE" "$OUT/qwen3asr-0.6b-text-bf16.gguf" "$OUT/qwen3asr-0.6b-text-q8_0.gguf.part" Q8_0
    mv "$OUT/qwen3asr-0.6b-text-q8_0.gguf.part" "$OUT/qwen3asr-0.6b-text-q8_0.gguf"
fi
ls -la "$OUT"/qwen3asr-*
