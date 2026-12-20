#!/usr/bin/env bash
# PHASE9 stage 1: GPU measurements of the llama.cpp Qwen3-TTS engine (run inside WSL).
#
#   bash scripts/phase9_tts_gpu.sh [bench|cancel|parity|soak|all]
#
# The GPU must be free of other work: stop echobridge-gateway / -tts / -asr-vllm first.
# Every run records the whole-card VRAM (nvidia-smi.exe, WSL has no per-process numbers)
# before the run and its peak during the run. Results go to $OUT (var/, not committed).
#   bench  : 5 texts x 3, sampled, voice mingyue; fused frame / per-step / per-step without CUDA graphs
#   cancel : cancel latency after 10 frames of audio, fused and per-step, 10 times each
#   parity : greedy codes, F32 fused vs HF fp32, Q8 fused vs Q8 per-step
#   soak   : 10 min continuous stream (fused) + scripts/tts_pop_check.py
set -euo pipefail

ROOT=${ROOT:-/mnt/e/Projects/EchoBridge}
OUT=${OUT:-$ROOT/var/bench/phase9/tts_gpu}
BENCH=${BENCH:-$HOME/build/echobridge/echobridge-tts-bench}
LIBS=${LIBS:-$HOME/build/fork-snap/bin}
M=${M:-$HOME/models/echobridge}
VOICE=${VOICE:-$HOME/.cache/echobridge/voices/mingyue/mingyue_v1.voice.json}
PY=${PY:-$HOME/.venvs/echobridge/bin/python}
SMI=/mnt/c/Windows/System32/nvidia-smi.exe
Q8=(--talker "$M/qwen3tts-0.6b-talker-q8_0.gguf" --mmproj "$M/qwen3tts-0.6b-mmproj-q8_0.gguf")
F32=(--talker "$M/qwen3tts-0.6b-talker-f32.gguf" --mmproj "$M/qwen3tts-0.6b-mmproj-f32.gguf")
export LD_LIBRARY_PATH=$LIBS
mkdir -p "$OUT"

vram() { "$SMI" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '\r '; }
busy() { "$SMI" --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d '\r '; }

# run NAME ENV... -- ARGS...: bench with the env vars set, stdout to NAME.log, VRAM to NAME.vram
run() {
    local name=$1; shift
    local envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    local idle; idle=$(vram)
    echo "== $name idle_vram_mib=$idle gpu_busy_pct=$(busy)"
    ( while :; do vram; sleep 0.5; done ) > "$OUT/$name.vram.trace" 2>/dev/null &
    local mon=$!
    env "${envs[@]}" "$BENCH" --voice-file "$VOICE" "$@" > "$OUT/$name.log" 2> "$OUT/$name.err" || {
        kill $mon; echo "FAILED: $name (see $OUT/$name.err)"; return 1; }
    kill $mon; wait $mon 2>/dev/null || true
    local peak; peak=$(sort -n "$OUT/$name.vram.trace" | tail -1)
    echo "{\"idle_vram_mib\":$idle,\"peak_vram_mib\":$peak,\"delta_mib\":$((peak - idle))}" > "$OUT/$name.vram"
    cat "$OUT/$name.vram"; tail -1 "$OUT/$name.log"
}

bench() {
    # two rounds, configurations interleaved, so drift shows as a round-to-round difference
    for round in 1 2; do
        mkdir -p "$OUT/fused_r$round"
        run "fused_r$round" MTMD_QWEN3TTS_FUSED=1 -- "${Q8[@]}" --repeat 3 --out-dir "$OUT/fused_r$round" \
            --codes-out "$OUT/fused_r$round/codes.jsonl"
        run "perstep_r$round" MTMD_QWEN3TTS_FUSED=0 -- "${Q8[@]}" --repeat 3
        run "perstep_nograph_r$round" MTMD_QWEN3TTS_FUSED=0 GGML_CUDA_DISABLE_GRAPHS=1 -- "${Q8[@]}" --repeat 3
    done
}

cancel() {
    run cancel_fused MTMD_QWEN3TTS_FUSED=1 -- "${Q8[@]}" --repeat 10 --cancel-after 10
    run cancel_perstep MTMD_QWEN3TTS_FUSED=0 -- "${Q8[@]}" --repeat 10 --cancel-after 10
}

parity() {
    run greedy_f32_fused MTMD_QWEN3TTS_FUSED=1 -- "${F32[@]}" --greedy --codes-out "$OUT/greedy_f32_fused.jsonl"
    run greedy_q8_fused MTMD_QWEN3TTS_FUSED=1 -- "${Q8[@]}" --greedy --codes-out "$OUT/greedy_q8_fused.jsonl"
    run greedy_q8_perstep MTMD_QWEN3TTS_FUSED=0 -- "${Q8[@]}" --greedy --codes-out "$OUT/greedy_q8_perstep.jsonl"
    cd "$ROOT"
    echo "== F32 fused vs HF fp32";  "$PY" scripts/qwen3tts_parity.py --ref var/ref/qwen3tts --codes "$OUT/greedy_f32_fused.jsonl" | tee "$OUT/parity_f32_fused_vs_hf.txt"
    echo "== Q8 fused vs HF fp32";   "$PY" scripts/qwen3tts_parity.py --ref var/ref/qwen3tts --codes "$OUT/greedy_q8_fused.jsonl" | tee "$OUT/parity_q8_fused_vs_hf.txt"
    echo "== Q8 per-step vs HF fp32"; "$PY" scripts/qwen3tts_parity.py --ref var/ref/qwen3tts --codes "$OUT/greedy_q8_perstep.jsonl" | tee "$OUT/parity_q8_perstep_vs_hf.txt"
    echo "== Q8 fused vs Q8 per-step"; "$PY" scripts/qwen3tts_parity.py --ref-codes "$OUT/greedy_q8_perstep.jsonl" --codes "$OUT/greedy_q8_fused.jsonl" | tee "$OUT/parity_q8_fused_vs_perstep.txt"
}

soak() {
    mkdir -p "$OUT/soak"
    run soak MTMD_QWEN3TTS_FUSED=1 -- "${Q8[@]}" --soak 600 --out-dir "$OUT/soak"
    cd "$ROOT"
    "$PY" scripts/tts_pop_check.py "$OUT/soak" --out "$OUT/soak/pop_check.json"
}

case "${1:-all}" in
    bench) bench ;;
    cancel) cancel ;;
    parity) parity ;;
    soak) soak ;;
    all) bench; cancel; parity; soak ;;
    *) echo "usage: $0 [bench|cancel|parity|soak|all]"; exit 2 ;;
esac
