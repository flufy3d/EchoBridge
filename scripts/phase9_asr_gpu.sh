#!/usr/bin/env bash
# PHASE9 stage 2: checks of the llama.cpp Qwen3-ASR engine (run inside WSL).
#
#   bash scripts/phase9_asr_gpu.sh [selftest|parity-cpu|parity-gpu-f32|parity-gpu-q8|parity|compare|all]
#   [PATHMODE=fast|seq] [TIE_MARGIN=X] bash scripts/phase9_asr_gpu.sh cer CFG [idle|tts]
#        CFG (text+mmproj): q8q8 q8f16 f16f16 bf16q8 bf16f16 f32f32 (precision ceiling) q8e16q8 q8e16f16 q8eb16q8 q8o16q8 q8eo16q8 (e: F16 token_embd, host; o: F16 output head)
#   [PATHMODE=fast|seq] bash scripts/phase9_asr_gpu.sh soak CFG [SECONDS]
#   [CFG=bf16f16] [ROUNDS=R] [LIMIT=N] [PARTIAL_EVERY_MS=N] [TIE_MARGIN=X] bash scripts/phase9_asr_gpu.sh stream|stream-nolead SET [idle|tts]
#
# The GPU must be free of other work (stop echobridge-gateway / -tts / -asr-vllm first).
# GPU runs record the whole-card VRAM (nvidia-smi.exe; WSL has no per-process numbers).
# Results go to $OUT (var/, not committed).
#   selftest : asr_text helpers against cases generated from the Python they replace
#   parity-* : sequential path on the 10 reference files (phase 2 plan §5, P0-P4) against
#              the HF CPU F32 reference ($REF); F32 must match exactly, Q8 may diverge only at
#              an HF top-1/top-2 margin < 0.5.  Also P0 for the 5 hotword cases of
#              tests/blackbox/test_audio_asr.py (prompt only, one file).
#              $REF_FF (HF on the mel with the fork's 2^-24 power floor) separates the known
#              mel-floor difference from the rest of the pipeline.
#   cer      : FLEURS-100 in the asr_cer.py condition (forced Chinese, no context, vLLM token cap),
#              idle, or with our TTS looping in the same process (plan §4.2).
#              PATHMODE=fast (default, production): per file a partial on the file minus the last
#              DRAFT_CUT_MS (default 1000), then the final with the partial's tokens as draft;
#              FULL_DRAFT=1 adds the early == final pass (draft = the final's tokens, same PCM);
#              MARGINS=1 records the per-token top-1/top-2 margins (P5).  PATHMODE=seq: the
#              sequential pass.
#              Hyps, score and bench summary (+ VRAM) go to $P9/asr_{hyp,cer_ours}_CFG_COND[_fast][_TAG].*
#              (seq keeps the names without _fast).
#              TAG=name keeps a variant run apart, e.g. the TTS-contention check with a smaller
#              fused-frame grid: TAG=grid46 GGML_CUDA_QWEN3TTS_GRID=46 ... cer q8q8 tts
#   stream   : latency through eb::AsrStream (plan §4.3, gate 2): the gateway's VAD timeline
#              var/asr_eval/vad_timeline/SET.jsonl (SET = bench4 | fleurs100) replayed in real time,
#              idle or with our TTS looping in the same process.  ROUNDS (default 5 for bench4, 1
#              otherwise), LIMIT=N streams (iteration), PARTIAL_EVERY_MS (default 1000), TAG.
#              stream-nolead: early/resume ignored, the final pass starts at the VAD final (L_nolead).
#              Rows $P9/asr_stream_CFG_SET_COND[_nolead][_peN][_rR][_vVOICE][_limN][_TAG].jsonl (_rR when
#              ROUNDS is not the set's default, _vVOICE when VOICE is set with tts), summary (+ load,
#              VRAM, build) next to it (.summary.json), logs $OUT/stream_*.
#   TIE_MARGIN=X : the fast path's tie guard for cer / soak / stream (bench default 0.25; 0 off): a fast
#              final or speculative pass with a top-1/top-2 margin below X re-runs on the sequential path.
#              A value other than 0.25 adds _tmX to the result names.
#   cer and stream summaries carry "build": sha1 + mtime of the bench binary and of the engine
#   sources, taken when the run starts, and sources_newer_than_binary (a stale build).
#   soak     : TTS + ASR in one process for SECONDS (default 600), the manifest looped; every
#              loop must give the first loop's tokens (R3: two contexts on two threads);
#              PATHMODE as for cer ($OUT/soak_CFG[_fast].*)
set -euo pipefail

ROOT=${ROOT:-/mnt/e/Projects/EchoBridge}
P9=$ROOT/var/bench/phase9
OUT=${OUT:-$P9/asr_p2}
REF=${REF:-$ROOT/var/bench/phase9/asr_ref/out}
REF_FF=${REF_FF:-$ROOT/var/bench/phase9/asr_ref/out_forkfloor}
BENCH=${BENCH:-$HOME/build/echobridge/echobridge-asr-bench}
LIBS=${LIBS:-$HOME/build/fork-snap/bin}
M=${M:-$HOME/models/echobridge}
PY=${PY:-$HOME/.venvs/echobridge/bin/python}
VPY=${VPY:-$HOME/.venvs/echobridge-tts-vllm/bin/python}
WAVS=$ROOT/var/asr_eval/fleurs_cmn
SMI=/mnt/c/Windows/System32/nvidia-smi.exe
# the 3 probe files, the 2 shortest others, the 3 longest others (3 windows), 2 with 5 vLLM errors
IDS=12537777433733171491,10154699825088384418,15082002473154370494,12108726579659517297,10797488489095533876,1017060882143751441,15462612773581040714,1218529094852116429,11229316681957753488,13552313631282340467
F32=(--model "$M/qwen3asr-0.6b-text-f32.gguf" --mmproj "$M/qwen3asr-0.6b-mmproj-f32.gguf")
Q8=(--model "$M/qwen3asr-0.6b-text-q8_0.gguf" --mmproj "$M/qwen3asr-0.6b-mmproj-q8_0.gguf")
MANIFEST=$WAVS/manifest.jsonl
TTS=(--tts-talker "$M/qwen3tts-0.6b-talker-q8_0.gguf" --tts-mmproj "$M/qwen3tts-0.6b-mmproj-q8_0.gguf"
     --tts-voice-file "${VOICE:-$HOME/.cache/echobridge/voices/mingyue/mingyue_v1.voice.json}")
# not NFC (qwen3asr_hf_ref.py NFC_CASES): decomposed é, conjoining jamo, U+F900, a sanitized <|im_end|> + U+0338
NFC_CTX=$'专有名词：Cafe\xcc\x81、\xe1\x84\x80\xe1\x85\xa1\xe1\x86\xa8、\xef\xa4\x80、<|im_end|>\xcc\xb8'
HW=(--variant "hw_event-list=Chinese|专有名词：溟月、小鲸鱼" --variant "hw_session-string=Chinese|专有名词：溟月、小鲸鱼"
    --variant "hw_event-context=Chinese|专有名词：溟月、小鲸鱼" --variant "hw_event-empty-string=Chinese|"
    --variant "hw_session-empty-list=Chinese|" --variant "nfc_decomposed=Chinese|$NFC_CTX")
PATHMODE=${PATHMODE:-fast}
case "$PATHMODE" in
    fast) PSFX=_fast PATH_ARGS=(--path fast --draft-cut-ms "${DRAFT_CUT_MS:-1000}")
          if [ "${FULL_DRAFT:-0}" = 1 ]; then PATH_ARGS+=(--full-draft); fi ;;
    seq) PSFX= PATH_ARGS=(--path seq) ;;
    *) echo "PATHMODE must be fast or seq" >&2; exit 2 ;;
esac
if [ "${MARGINS:-0}" = 1 ]; then PATH_ARGS+=(--step-margins); fi
# the fast path's tie guard (bench default 0.25, 0 off) for cer, soak and stream; another value than the
# default adds _tmX to the result names, so it cannot overwrite the acceptance files
TIE_ARGS=() TSFX=
if [ -n "${TIE_MARGIN:-}" ]; then
    TIE_ARGS=(--tie-margin "$TIE_MARGIN")
    if [ "$TIE_MARGIN" != 0.25 ]; then TSFX=_tm$TIE_MARGIN; fi
fi
export LD_LIBRARY_PATH=$LIBS
mkdir -p "$OUT"

vram() { "$SMI" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '\r '; }

# The VRAM sampler: "elapsed_s mib" every 0.5 s into a file.  One nvidia-smi.exe failure must not
# end it, and it must not outlive the script (a failed command under set -e, or a signal).
MON=
trap 'if [ -n "$MON" ]; then kill "$MON" 2>/dev/null || true; fi' EXIT
mon_start() {
    local t0; t0=$(date +%s.%N)
    ( while :; do echo "$(echo "$(date +%s.%N) - $t0" | bc) $(vram || true)"; sleep 0.5; done ) > "$1" 2>/dev/null &
    MON=$!
}
mon_stop() {
    kill "$MON" 2>/dev/null || true
    wait "$MON" 2>/dev/null || true
    MON=
}
peak_mib() { awk '{print $2}' "$1" | sort -n | tail -1; }

# provenance of a result (JSON): the bench binary and the engine sources (sha1, mtime), and whether a
# source is newer than the binary (the result then does not come from the sources as they are)
build_info() {
    local f out="" stale=false
    for f in "$BENCH" "$ROOT"/engine/CMakeLists.txt "$ROOT"/engine/src/* "$ROOT"/engine/tools/asr_bench.cpp \
             "$ROOT"/engine/tools/bench_util.h; do
        out+="\"${f#"$ROOT"/}\":{\"sha1\":\"$(sha1sum "$f" | cut -c1-40)\",\"mtime\":\"$(date -r "$f" -Iseconds)\"},"
        if [ "$f" != "$BENCH" ] && [ "$f" -nt "$BENCH" ]; then stale=true; fi
    done
    echo "{${out}\"sources_newer_than_binary\":$stale}"
}

# text + mmproj files of a CER configuration (e16: Q8_0 text with an F16 token embedding / tied lm_head)
cfg_args() {
    local t m
    case "$1" in
        q8q8) t=text-q8_0 m=mmproj-q8_0 ;;
        q8f16) t=text-q8_0 m=mmproj-f16 ;;
        f16f16) t=text-f16 m=mmproj-f16 ;;
        bf16q8) t=text-bf16 m=mmproj-q8_0 ;;
        bf16f16) t=text-bf16 m=mmproj-f16 ;;
        f32f32) t=text-f32 m=mmproj-f32 ;;
        q8e16q8) t=text-q8_0-ef16 m=mmproj-q8_0 ;;
        q8eb16q8) t=text-q8_0-ebf16 m=mmproj-q8_0 ;;
        q8o16q8) t=text-q8_0-of16 m=mmproj-q8_0 ;;
        q8eo16q8) t=text-q8_0-eof16 m=mmproj-q8_0 ;;
        q8e16f16) t=text-q8_0-ef16 m=mmproj-f16 ;;
        *) echo "unknown CER configuration $1" >&2; exit 2 ;;
    esac
    echo --model "$M/qwen3asr-0.6b-$t.gguf" --mmproj "$M/qwen3asr-0.6b-$m.gguf"
}

# run_traced NAME BIN ARGS...: BIN with VRAM sampled (elapsed_s mib), stdout NAME.log, stderr NAME.err
run_traced() {
    local name=$1 bin=$2; shift 2
    local idle; idle=$(vram)
    echo "== $name idle_vram_mib=$idle"
    mon_start "$OUT/$name.vram.trace"
    local rc=0
    "$bin" "$@" > "$OUT/$name.log" 2> "$OUT/$name.err" || rc=$?
    mon_stop
    local peak delta=null; peak=$(peak_mib "$OUT/$name.vram.trace")
    if [ -n "$peak" ]; then delta=$((peak - idle)); fi
    echo "{\"idle_vram_mib\":$idle,\"peak_vram_mib\":${peak:-null},\"delta_mib\":$delta,\"exit\":$rc}" > "$OUT/$name.vram"
    cat "$OUT/$name.vram"
    grep -n -i "cuda error\|error:\|abort\|segfault" "$OUT/$name.err" || true
    return $rc
}

# cer CFG [idle|tts]
cer() {
    local cfg=$1 cond=${2:-idle} extra=() tag=${TAG:+_$TAG}
    if [ "$cond" = tts ]; then extra=("${TTS[@]}"); fi
    local sfx=${cond}$PSFX$TSFX$tag
    local name=cer_${cfg}_$sfx hyp=$P9/asr_hyp_${cfg}_$sfx.jsonl res=$P9/asr_cer_ours_${cfg}_$sfx.json build
    build=$(build_info)
    # shellcheck disable=SC2046
    run_traced "$name" "$BENCH" $(cfg_args "$cfg") "${extra[@]}" --manifest "$MANIFEST" --hyp-out "$hyp" --max-new vllm \
        "${PATH_ARGS[@]}" "${TIE_ARGS[@]}"
    cd "$ROOT"
    "$PY" scripts/asr_cer.py score --manifest "$MANIFEST" --hyp "$hyp" --out "$res"
    # the bench summary next to the score: load line, summary line (TTS stats with tts), VRAM
    { echo "{\"condition\":\"$cond\",\"config\":\"$cfg\",\"tag\":\"${TAG:-}\",\"path\":\"$PATHMODE\",\"tie_margin_env\":\"${TIE_MARGIN:-}\",\"build\":$build,"
      echo "\"qwen3tts_grid\":\"${GGML_CUDA_QWEN3TTS_GRID:-}\",\"load\":$(head -1 "$OUT/$name.log"),"
      echo "\"bench\":$(grep '^{"summary"' "$OUT/$name.log" | tail -1),\"vram\":$(cat "$OUT/$name.vram")}"; } \
        > "${res%.json}.bench.json"
}

# tts-alone: the TTS load's text and engine settings without ASR (baseline for RTF and stalls under ASR)
tts_alone() {
    local name=tts_alone${TAG:+_$TAG}
    run_traced "$name" "$(dirname "$BENCH")/echobridge-tts-bench" "${TTS[@]/--tts-/--}" --repeat 10 \
        --text "今天天气很好，我们一起去公园散步吧，路上可以看看花，听听鸟叫，再买一杯热乎乎的奶茶，慢慢走回家。"
    tail -1 "$OUT/$name.log"
}

# soak CFG [SECONDS]
soak() {
    local cfg=$1 secs=${2:-600} name=soak_$1$PSFX$TSFX
    # shellcheck disable=SC2046
    run_traced "$name" "$BENCH" $(cfg_args "$cfg") "${TTS[@]}" --manifest "$MANIFEST" --hyp-out "$OUT/$name.hyp.jsonl" \
        --max-new vllm "${PATH_ARGS[@]}" "${TIE_ARGS[@]}" --soak "$secs"
    tail -2 "$OUT/$name.log"
}

# stream SET [idle|tts] [nolead]
stream() {
    local set=$1 cond=${2:-idle} nolead=${3:-} cfg=${CFG:-bf16f16} extra=() sargs=()
    local def_rounds=1; if [ "$set" = bench4 ]; then def_rounds=5; fi
    local rounds=${ROUNDS:-$def_rounds}
    local tl=$ROOT/var/asr_eval/vad_timeline/$set.jsonl
    if [ ! -f "$tl" ]; then echo "no timeline $tl (scripts/asr_vad_timeline.py)" >&2; exit 2; fi
    if [ "$cond" = tts ]; then extra=("${TTS[@]}"); fi
    local sfx=${cfg}_${set}_$cond
    if [ -n "$nolead" ]; then sfx+=_nolead; sargs+=(--no-early); fi
    if [ -n "${PARTIAL_EVERY_MS:-}" ]; then sargs+=(--partial-every-ms "$PARTIAL_EVERY_MS")
        if [ "$PARTIAL_EVERY_MS" != 1000 ]; then sfx+=_pe$PARTIAL_EVERY_MS; fi; fi
    # a smoke with other rounds or another voice must not overwrite the acceptance files
    if [ "$rounds" != "$def_rounds" ]; then sfx+=_r$rounds; fi
    if [ -n "${VOICE:-}" ] && [ "$cond" = tts ]; then sfx+=_v$(basename "$VOICE" .voice.json); fi
    if [ -n "${LIMIT:-}" ]; then sargs+=(--limit-streams "$LIMIT"); sfx+=_lim$LIMIT; fi
    sfx+=$TSFX${TAG:+_$TAG}
    local name=stream_$sfx rows=$P9/asr_stream_$sfx.jsonl rc=0 build
    build=$(build_info)
    # shellcheck disable=SC2046
    run_traced "$name" "$BENCH" $(cfg_args "$cfg") "${extra[@]}" --stream --timeline "$tl" --rounds "$rounds" \
        --stream-out "$rows" "${sargs[@]}" "${TIE_ARGS[@]}" || rc=$?
    { echo "{\"condition\":\"$cond\",\"config\":\"$cfg\",\"set\":\"$set\",\"mode\":\"${nolead:-early}\",\"tag\":\"${TAG:-}\","
      echo "\"tie_margin_env\":\"${TIE_MARGIN:-}\","
      echo "\"rounds\":$rounds,\"voice\":\"${VOICE:-}\",\"build\":$build,"
      echo "\"load\":$(head -1 "$OUT/$name.log"),"
      echo "\"bench\":$(grep '^{"summary"' "$OUT/$name.log" | tail -1),\"vram\":$(cat "$OUT/$name.vram")}"; } \
        > "$P9/asr_stream_$sfx.summary.json"
    tail -1 "$OUT/$name.log"
    return $rc
}

selftest() {
    cd "$ROOT"
    CUDA_VISIBLE_DEVICES= "$VPY" scripts/qwen3asr_text_cases.py --out "$OUT/asr_text_cases.json"
    "$BENCH" --selftest "$OUT/asr_text_cases.json" | tee "$OUT/selftest.txt"
}

# parity NAME STRICT(0|1) GPU(0|1) ARGS...: dumps to $OUT/NAME, compares with both references
parity() {
    local name=$1 strict=$2 gpu=$3; shift 3
    local dir=$OUT/$name env=() rc=0
    rm -rf "$dir"; mkdir -p "$dir"
    if [ "$gpu" = 0 ]; then env=(CUDA_VISIBLE_DEVICES=); fi
    if [ "$gpu" = 1 ]; then
        echo "== $name idle_vram_mib=$(vram)"
        mon_start "$dir/vram.trace"
    fi
    env "${env[@]}" "$BENCH" "$@" --parity-dir "$dir" --wav-dir "$WAVS" --ids "$IDS" > "$dir/bench.log" 2> "$dir/bench.err" \
        || rc=$?
    env "${env[@]}" "$BENCH" "$@" --no-warmup --parity-dir "$dir" --wav-dir "$WAVS" --ids "${IDS%%,*}" --max-new 1 "${HW[@]}" \
        > "$dir/bench_hw.log" 2>> "$dir/bench.err" || rc=$?
    if [ "$gpu" = 1 ]; then
        mon_stop
        local peak; peak=$(peak_mib "$dir/vram.trace")
        echo "{\"peak_vram_mib\":${peak:-null}}" > "$dir/vram.json"; cat "$dir/vram.json"
    fi
    compare "$name" "$strict"
    return $rc
}

# compare NAME STRICT(0|1): the parity tables of an existing dump (e.g. after a reference changed)
compare() {
    local name=$1 strict=$2 dir=$OUT/$1
    local s=(); if [ "$strict" = 1 ]; then s=(--strict); fi
    cd "$ROOT"
    "$PY" scripts/qwen3asr_parity.py --ref "$REF" --dump "$dir" "${s[@]}" --label "$name vs HF" \
        --out "$dir/parity_hf.json" | tee "$dir/parity_hf.txt" || true
    if [ -d "$REF_FF" ]; then
        "$PY" scripts/qwen3asr_parity.py --ref "$REF_FF" --dump "$dir" "${s[@]}" --label "$name vs HF with the fork's mel floor" \
            --out "$dir/parity_hf_forkfloor.json" | tee "$dir/parity_hf_forkfloor.txt" || true
    fi
}

case "${1:-all}" in
    selftest) selftest ;;
    parity-cpu) parity parity_cpu_f32 1 0 "${F32[@]}" --cpu --threads 6 --no-warmup ;;
    parity-gpu-f32) parity parity_gpu_f32 1 1 "${F32[@]}" ;;
    parity-gpu-q8) parity parity_gpu_q8 0 1 "${Q8[@]}" ;;
    parity) parity parity_cpu_f32 1 0 "${F32[@]}" --cpu --threads 6 --no-warmup
            parity parity_gpu_f32 1 1 "${F32[@]}"
            parity parity_gpu_q8 0 1 "${Q8[@]}" ;;
    compare) compare parity_cpu_f32 1; compare parity_gpu_f32 1; compare parity_gpu_q8 0 ;;
    cer) cer "$2" "${3:-idle}" ;;
    soak) soak "$2" "${3:-600}" ;;
    stream) stream "$2" "${3:-idle}" ;;
    stream-nolead) stream "$2" "${3:-idle}" nolead ;;
    tts-alone) tts_alone ;;
    all) selftest; "$0" parity ;;
    *) echo "usage: $0 [selftest|parity-cpu|parity-gpu-f32|parity-gpu-q8|parity|compare|all|cer CFG [idle|tts]|soak CFG [S]|stream SET [idle|tts]|stream-nolead SET [idle|tts]]"; exit 2 ;;
esac
