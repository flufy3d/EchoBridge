#!/usr/bin/env bash
# Convert Qwen3-TTS-12Hz-0.6B-Base to GGUF with the fork's converter (CPU only, run inside WSL).
# Q8_0 is what the engine runs; F32 is only for the bit-level parity check against HF (docs/PHASE9.md §2.2).
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
PY=~/.venvs/echobridge-tts-vllm/bin/python
SRC=~/.cache/echobridge/models/Qwen3-TTS-12Hz-0.6B-Base
OUT=~/models/echobridge
cd ~/src/llama.cpp
export PYTHONPATH=$PWD/gguf-py
/usr/bin/time -f "talker bf16 %e s, %M KB" $PY convert_hf_to_gguf.py "$SRC" --outtype bf16 --outfile $OUT/qwen3tts-0.6b-talker-bf16.gguf
/usr/bin/time -f "mmproj bf16 %e s, %M KB" $PY convert_hf_to_gguf.py "$SRC" --mmproj --outtype bf16 --outfile $OUT/qwen3tts-0.6b-mmproj-bf16.gguf
/usr/bin/time -f "mmproj q8 %e s, %M KB" $PY convert_hf_to_gguf.py "$SRC" --mmproj --outtype q8_0 --outfile $OUT/qwen3tts-0.6b-mmproj-q8_0.gguf
/usr/bin/time -f "talker f32 %e s, %M KB" $PY convert_hf_to_gguf.py "$SRC" --outtype f32 --outfile $OUT/qwen3tts-0.6b-talker-f32.gguf
/usr/bin/time -f "mmproj f32 %e s, %M KB" $PY convert_hf_to_gguf.py "$SRC" --mmproj --outtype f32 --outfile $OUT/qwen3tts-0.6b-mmproj-f32.gguf
build/bin/llama-quantize $OUT/qwen3tts-0.6b-talker-bf16.gguf $OUT/qwen3tts-0.6b-talker-q8_0.gguf Q8_0
ls -la $OUT
