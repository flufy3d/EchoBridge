#!/usr/bin/env bash
# Convert Qwen3-ASR-0.6B to GGUF with the fork's converter (CPU only, run inside WSL).
# The engine runs text Q8_0 + mmproj Q8_0; F16/BF16 are fallbacks and the quantize source;
# the F32 pair is only for the parity check against HF (phase2 plan §2, §5).
# Files that already exist are kept, so a re-run only adds what is missing.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
PY=~/.venvs/echobridge-tts-vllm/bin/python
SRC=~/.cache/echobridge/models/Qwen3-ASR-0.6B
OUT=~/models/echobridge
cd ~/src/llama.cpp
export PYTHONPATH=$PWD/gguf-py

# conv LABEL OUTFILE ARGS...: convert_hf_to_gguf.py unless OUTFILE exists
conv() {
    local label=$1 out=$2; shift 2
    if [ -s "$out" ]; then echo "$label: keep $out"; return; fi
    /usr/bin/time -f "$label %e s, %M KB" $PY convert_hf_to_gguf.py "$SRC" "$@" --outfile "$out"
}

conv "text bf16"   $OUT/qwen3asr-0.6b-text-bf16.gguf   --outtype bf16
conv "text f16"    $OUT/qwen3asr-0.6b-text-f16.gguf    --outtype f16
conv "text f32"    $OUT/qwen3asr-0.6b-text-f32.gguf    --outtype f32
conv "mmproj f16"  $OUT/qwen3asr-0.6b-mmproj-f16.gguf  --mmproj --outtype f16
conv "mmproj q8"   $OUT/qwen3asr-0.6b-mmproj-q8_0.gguf --mmproj --outtype q8_0
conv "mmproj f32"  $OUT/qwen3asr-0.6b-mmproj-f32.gguf  --mmproj --outtype f32
if [ -s $OUT/qwen3asr-0.6b-text-q8_0.gguf ]; then
    echo "text q8: keep $OUT/qwen3asr-0.6b-text-q8_0.gguf"
else
    /usr/bin/time -f "text q8 (quantize) %e s, %M KB" \
        build/bin/llama-quantize $OUT/qwen3asr-0.6b-text-bf16.gguf $OUT/qwen3asr-0.6b-text-q8_0.gguf Q8_0
fi
ls -la $OUT/qwen3asr-*
