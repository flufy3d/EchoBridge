#!/usr/bin/env bash
# Convert Qwen3-0.6B (the PHASE9 Phase 4 pre-emptive phrase model) to GGUF with the fork's converter.
# CPU only, run inside WSL, no download: the source is the cached HF snapshot (phase4_plan.md §4).
# Q4_K_M is what the engine loads; BF16 is the quantize source; F32 is only for the HF parity check (step 3).
# Plain Q4_K_M, no imatrix. The converter and llama-quantize come from the adopted fork state (b318622f6),
# whose libraries are the ones in ~/build/fork-snap/bin.
# Files that already exist are kept, so a re-run only adds what is missing. Each file is written to
# <name>.part first and renamed when complete, so an interrupted run never leaves a file that looks done.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
PY=~/.venvs/echobridge-tts-vllm/bin/python
SRC=~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
OUT=~/models/echobridge
QUANTIZE=~/src/llama.cpp/build/bin/llama-quantize
cd ~/src/llama.cpp
export PYTHONPATH=$PWD/gguf-py
[ -s "$SRC/model.safetensors" ] || { echo "missing HF snapshot: $SRC" >&2; exit 1; }

# conv LABEL OUTFILE ARGS...: convert_hf_to_gguf.py unless OUTFILE exists
conv() {
    local label=$1 out=$2; shift 2
    if [ -s "$out" ]; then echo "$label: keep $out"; return; fi
    /usr/bin/time -f "$label %e s, %M KB" $PY convert_hf_to_gguf.py "$SRC" "$@" --outfile "$out.part"
    mv "$out.part" "$out"
}

conv "bf16" $OUT/qwen3-0.6b-bf16.gguf --outtype bf16
conv "f32"  $OUT/qwen3-0.6b-f32.gguf  --outtype f32
Q4=$OUT/qwen3-0.6b-q4_k_m.gguf
if [ -s $Q4 ]; then
    echo "q4_k_m: keep $Q4"
else
    LD_LIBRARY_PATH=~/build/fork-snap/bin /usr/bin/time -f "q4_k_m (quantize) %e s, %M KB" \
        $QUANTIZE $OUT/qwen3-0.6b-bf16.gguf $Q4.part Q4_K_M
    mv $Q4.part $Q4
fi
ls -la $OUT/qwen3-0.6b-*.gguf
sha256sum $OUT/qwen3-0.6b-*.gguf
