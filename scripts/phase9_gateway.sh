#!/usr/bin/env bash
# PHASE9 Phase 3: the C++ gateway (engine/, echobridge-server), plan v3 §3.3.  Run inside WSL.
#
#   bash scripts/phase9_gateway.sh build                    # cmake --build ~/build/echobridge (configures if needed)
#   bash scripts/phase9_gateway.sh selftest                 # gateway-tool --selftest cases.json voices_cases.json (CPU)
#   bash scripts/phase9_gateway.sh blackbox [pytest args]   # the black-box suite against echobridge-server
#   bash scripts/phase9_gateway.sh start [KEY=VALUE ...]    # a manual server in the background (env file + overrides)
#   bash scripts/phase9_gateway.sh stop                     # SIGINT the manual server, SIGKILL after 25 s
#   bash scripts/phase9_gateway.sh status                   # /healthz and /readyz of the manual server
#   bash scripts/phase9_gateway.sh vram [SECONDS] [CSV]     # nvidia-smi.exe every 0.5 s to a CSV (0 = until killed)
#   bash scripts/phase9_gateway.sh fixtures online [args]   # plan §9 step 6: scripts/phase9_fixtures_online.py
#   bash scripts/phase9_gateway.sh fixtures offline         # plan §9 step 4: vad_parity.py fixtures-dump + asr-bench
#   bash scripts/phase9_gateway.sh bench cpp N [--turns T] [--cold]   # plan §7.2 C run: server on 18787 + bench
#   bash scripts/phase9_gateway.sh bench py N [--turns T]   # bench client only, against running Py services
#   bash scripts/phase9_gateway.sh bench p4 A|B|C NAME [--turns T] [--cold] [--voice-cancels N] [--g MS] [--resend REPORT]
#                                                           # Phase 4 A/B arm (phase4_plan.md §8.8), see bench_p4
#   bash scripts/phase9_gateway.sh preempt-convert          # scripts/qwen3_preempt_convert.sh (CPU, keeps existing GGUFs)
#   bash scripts/phase9_gateway.sh preempt-eval CORPUS [OUT] [ARGS...]   # gateway-tool --preempt-eval (GPU lock)
#   bash scripts/phase9_gateway.sh preempt-eval --prompt-check|--outcome-check [ARGS...]   # verbatim (CPU)
#
# Phase 4 (step 6c): "bench cpp" and "bench p4" pass the live server log to bench_gateway.py (--server-log: the
# preempt/hop-line join, the llm-line positional join, G-M against the /metrics scrapes).  Every arm runs with
# LD_LIBRARY_PATH=$LIBS (fork-snap), arm A included.
#
# GPU rule: every GPU run (blackbox, start, fixtures, bench cpp/p4, preempt-eval on the GPU) reads nvidia-smi.exe first and holds $LOCK
# (flock ~/work/p3/gpu.lock) for its whole life; the manual server keeps the lock fd open until it exits.
# Only the Windows nvidia-smi.exe is used (never the Linux nvidia-smi inside WSL).
# Outer lock (bench cpp only): GPU_LOCK_FD=n means the caller (var/bench/phase9/gw/ab_day.sh) already holds
# $LOCK on the inherited fd n.  bench checks that fd and never opens and locks the file again (a second
# flock on a new fd would wait on the caller's lock forever).  "bench py" is a client: it takes no lock.
#
# The deployment env file is NOT shell syntax (two values hold unquoted spaces), so it is never sourced:
# load_env parses it as systemd EnvironmentFile and tests/blackbox/harness.py read_env_file do (KEY = text
# before the first '=', value = the rest, stripped, one pair of matching quotes removed).  No value from it
# is ever printed; after a manual run the log is checked for the token and the LLM key by count only.
#
# Env: ENV_FILE (default ~/.config/echobridge/echobridge.env), BUILD (~/build/echobridge), LIBS
# (~/build/fork-snap/bin), PORT (manual server, default 18931), OUT (var/bench/phase9/gw), LOCK.
# Phase 4: ARM_A_DIR (~/backup/p4/bin, the step-0 copy of 1eeb786d with its SHA1SUMS), P4_DIR (repo-relative
# output dir of bench p4, default var/bench/phase9/p4_ab), PREEMPT_GGUF (~/models/echobridge/qwen3-0.6b-q4_k_m.gguf),
# FORK_SNAP_REF (the step-0 fork-snap sha1 list, var/bench/phase9/p4_s0/sha1_fork_snap.txt).
set -euo pipefail

ROOT=${ROOT:-/mnt/e/Projects/EchoBridge}
BUILD=${BUILD:-$HOME/build/echobridge}
LIBS=${LIBS:-$HOME/build/fork-snap/bin}
SRV=${SRV:-$BUILD/echobridge-server}
TOOL=${TOOL:-$BUILD/echobridge-gateway-tool}
ENV_FILE=${ENV_FILE:-$HOME/.config/echobridge/echobridge.env}
PY=${PY:-$HOME/.venvs/echobridge/bin/python}
LOCK=${LOCK:-$HOME/work/p3/gpu.lock}
OUT=${OUT:-$ROOT/var/bench/phase9/gw}
RUN=${RUN:-$HOME/work/p3/gw}
PORT=${PORT:-18931}
SMI=/mnt/c/Windows/System32/nvidia-smi.exe
ARM_A_DIR=${ARM_A_DIR:-$HOME/backup/p4/bin}
P4_DIR=${P4_DIR:-var/bench/phase9/p4_ab}
PREEMPT_GGUF=${PREEMPT_GGUF:-$HOME/models/echobridge/qwen3-0.6b-q4_k_m.gguf}
FORK_SNAP_REF=${FORK_SNAP_REF:-$ROOT/var/bench/phase9/p4_s0/sha1_fork_snap.txt}
export LD_LIBRARY_PATH=$LIBS
mkdir -p "$OUT" "$RUN" "$(dirname "$LOCK")"
cd "$ROOT"

smi() { "$SMI" --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader | tr -d '\r'; }

# load_env FILE: export every KEY=rest pair of FILE into this shell.  Prints nothing.
load_env() {
    local line k v q
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line#"${line%%[![:space:]]*}"}"; line="${line%"${line##*[![:space:]]}"}"
        case "$line" in ''|'#'*) continue ;; *=*) ;; *) continue ;; esac
        k="${line%%=*}"; v="${line#*=}"
        k="${k%"${k##*[![:space:]]}"}"; v="${v#"${v%%[![:space:]]*}"}"
        if [ ${#v} -ge 2 ]; then
            q="${v:0:1}"
            if { [ "$q" = '"' ] || [ "$q" = "'" ]; } && [ "${v: -1}" = "$q" ]; then
                v="${v:1:${#v}-2}"
            fi
        fi
        export "$k=$v"
    done < "$1"
}

# vram_sampler CSV: background sampler, prints its pid
vram_sampler() {
    local csv=$1
    echo "time_s,memory_used_mib,utilization_pct" > "$csv"
    ( while :; do
          printf '%s,%s\n' "$(date +%s.%N | cut -c1-14)" \
              "$("$SMI" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d '\r ')" >> "$csv"
          sleep 0.5
      done ) >/dev/null 2>&1 &
    echo $!
}

vram_peak() {  # CSV -> "peak MiB (n samples)"
    awk -F, 'NR > 1 { if ($2 > m) m = $2; n++ } END { printf "%d MiB peak over %d samples", m, n }' "$1"
}

cmd_build() {
    export PATH=$HOME/.local/bin:/usr/local/cuda/bin:$PATH
    if [ ! -f "$BUILD/build.ninja" ]; then
        cmake -S "$ROOT/engine" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CPP_BUILD_DIR="$HOME/build/fork-snap"
    fi
    local log=$RUN/build.$(date +%Y%m%d-%H%M%S).log
    set +e
    cmake --build "$BUILD" 2>&1 | tee "$log"
    local rc=${PIPESTATUS[0]}
    set -e
    echo "build rc=$rc warnings=$(grep -c 'warning:' "$log" || true) errors=$(grep -c 'error:' "$log" || true) log=$log"
    for b in echobridge-server echobridge-gateway-tool echobridge-asr-bench echobridge-tts-bench; do
        [ -f "$BUILD/$b" ] && echo "$b $(sha1sum "$BUILD/$b" | cut -c1-40)"
    done
    return "$rc"
}

cmd_selftest() {
    local files=(var/gateway_selftest/cases.json var/gateway_selftest/voices_cases.json)
    if [ -f var/gateway_selftest/preempt_cases.json ]; then
        files+=(var/gateway_selftest/preempt_cases.json)
    fi
    "$TOOL" --selftest "${files[@]}"
}

cmd_blackbox() {
    local tag; tag=$(date +%Y%m%d-%H%M%S)
    local csv=$RUN/blackbox.$tag.vram.csv
    echo "== blackbox $* | server $(sha1sum "$SRV" | cut -c1-40) | nvidia-smi before: $(smi) | load $(cut -d' ' -f1-3 /proc/loadavg)"
    # Without ECHOBRIDGE_BB_CMD the harness starts the Python gateway (its default target): never let that
    # happen from here.  The server path goes into the locked shell as an argument, and that shell refuses
    # to run pytest unless it is an executable file.
    [ -x "$SRV" ] || { echo "no server binary $SRV"; return 2; }
    local t0; t0=$(date +%s.%N)
    set +e
    flock "$LOCK" bash -c '
        csv=$1; smi=$2; srv=$3; shift 3
        [ -n "$srv" ] && [ -x "$srv" ] || { echo "refusing: no C++ server binary ($srv)"; exit 2; }
        echo "time_s,memory_used_mib,utilization_pct" > "$csv"
        ( while :; do printf "%s,%s\n" "$(date +%s.%N | cut -c1-14)" \
              "$("$smi" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d "\r ")" >> "$csv"
              sleep 0.5; done ) >/dev/null 2>&1 &
        mon=$!
        ECHOBRIDGE_BB_CMD="$srv" bash scripts/test_blackbox.sh "$@"
        rc=$?
        kill $mon 2>/dev/null; wait $mon 2>/dev/null
        exit $rc' _ "$csv" "$SMI" "$SRV" "$@"
    local rc=$?
    set -e
    echo "== blackbox rc=$rc wall $(echo "$(date +%s.%N) - $t0" | bc -l | xargs printf '%.1f') s | VRAM $(vram_peak "$csv") ($csv) | nvidia-smi after: $(smi)"
    return "$rc"
}

pidfile=$RUN/server.pid
# Set by cmd_start / cmd_stop for the bench: ms from launch to /readyz 200; ms from SIGINT to exit, exit rc
# (only when the server is this shell's child, as in bench; else 127), 1 if SIGKILL was needed.
READY_MS=""; STOP_MS=""; STOP_RC=""; STOP_KILL=0
LOCK_HELD=0   # 1: this shell already holds $LOCK (bench_lock); cmd_start must not lock it again

# alive PID: the process exists and is not a zombie (a child of this shell stays a zombie until reaped)
alive() {
    local s; s=$(sed -n 's/^.*) \(.\).*$/\1/p' "/proc/$1/stat" 2>/dev/null) || return 1
    [ -n "$s" ] && [ "$s" != Z ]
}

cmd_start() {
    if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
        echo "a manual server already runs (pid $(cat "$pidfile"))"; return 1
    fi
    [ -f "$ENV_FILE" ] || { echo "no env file $ENV_FILE"; return 1; }
    local tag; tag=$(date +%Y%m%d-%H%M%S)
    local log=$RUN/server.$tag.log
    echo "nvidia-smi before: $(smi)"
    READY_MS=""
    local t0; t0=$(date +%s.%N)   # before the launch: the bench's (cold) start time counts from here
    (
        load_env "$ENV_FILE"
        export ECHOBRIDGE_PORT=$PORT ECHOBRIDGE_BIND=127.0.0.1
        for kv in "$@"; do export "$kv"; done   # overrides (KEY=VALUE); never echoed
        # LOCK_HELD=1 (bench): this shell holds $LOCK on an fd the server inherits and keeps until it exits
        if [ "$LOCK_HELD" != 1 ]; then
            exec 9>"$LOCK"
            if ! flock -w 5 9; then echo "GPU lock busy ($LOCK): not starting" >&2; exit 3; fi
        fi
        exec setsid "$SRV" > "$log" 2>&1 < /dev/null
    ) &
    local pid=$!
    echo "$pid" > "$pidfile"
    echo "$log" > "$RUN/server.log_path"
    echo "started pid $pid port $PORT log $log"
    for _ in $(seq 1 6000); do
        if ! alive "$pid"; then echo "server exited early; tail of the log:"; tail -5 "$log"; return 1; fi
        if [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/readyz")" = 200 ]; then
            READY_MS=$(echo "($(date +%s.%N) - $t0) * 1000" | bc -l | xargs printf '%.0f')
            echo "ready after $READY_MS ms; nvidia-smi: $(smi)"
            return 0
        fi
        sleep 0.1
    done
    echo "not ready in 600 s"; return 1
}

cmd_stop() {
    STOP_MS=""; STOP_RC=""; STOP_KILL=0
    [ -f "$pidfile" ] || { echo "no manual server"; return 0; }
    local pid; pid=$(cat "$pidfile")
    if ! alive "$pid"; then echo "pid $pid not running"; rm -f "$pidfile"; return 0; fi
    local t0; t0=$(date +%s.%N)
    kill -INT "$pid"
    for _ in $(seq 1 250); do alive "$pid" || break; sleep 0.1; done
    if alive "$pid"; then echo "no exit after 25 s: SIGKILL"; STOP_KILL=1; kill -KILL "$pid"; fi
    local rc=0
    wait "$pid" 2>/dev/null || rc=$?
    STOP_RC=$rc
    STOP_MS=$(echo "($(date +%s.%N) - $t0) * 1000" | bc -l | xargs printf '%.0f')
    echo "stopped pid $pid in $STOP_MS ms (wait rc $STOP_RC); nvidia-smi: $(smi)"
    rm -f "$pidfile"
    local log; log=$(cat "$RUN/server.log_path" 2>/dev/null || true)
    if [ -n "$log" ] && [ -f "$log" ]; then
        ( load_env "$ENV_FILE"
          tok=0; key=0
          [ -n "${ECHOBRIDGE_TOKEN:-}" ] && tok=$(grep -c -F -- "$ECHOBRIDGE_TOKEN" "$log" || true)
          [ -n "${ECHOBRIDGE_LLM_API_KEY:-}" ] && key=$(grep -c -F -- "$ECHOBRIDGE_LLM_API_KEY" "$log" || true)
          echo "log $log: lines with the token $tok, with the LLM key $key" )
    fi
}

cmd_status() {
    curl -s --max-time 3 "http://127.0.0.1:$PORT/healthz"; echo
    curl -s --max-time 3 "http://127.0.0.1:$PORT/readyz"; echo
}

cmd_vram() {
    local secs=${1:-0} csv=${2:-$RUN/vram.$(date +%Y%m%d-%H%M%S).csv}
    local mon; mon=$(vram_sampler "$csv")
    trap "kill $mon 2>/dev/null; echo \"$csv: \$(vram_peak $csv)\"" INT TERM
    if [ "$secs" -gt 0 ]; then
        sleep "$secs"
    else
        while kill -0 "$mon" 2>/dev/null; do sleep 1; done
    fi
    trap - INT TERM
    kill "$mon" 2>/dev/null || true
    echo "$csv: $(vram_peak "$csv")"
}

cmd_fixtures() {
    local mode=${1:-online}; shift || true
    case "$mode" in
        online)
            echo "nvidia-smi before: $(smi)"
            flock "$LOCK" env ECHOBRIDGE_BB_CMD="$SRV" PYTHONPATH=. "$PY" scripts/phase9_fixtures_online.py "$@"
            echo "nvidia-smi after: $(smi)"
            ;;
        offline)
            # the VAD module's gate 4 (p3_vad REPORT §Gate 4) with the main build: VAD dumps at leads 0..1200 ms,
            # idle and playback, through echobridge-asr-bench fast and seq, hotword.wav also with hotwords
            local d=${FIXDIR:-$OUT/fixtures_offline}
            local M=(--model "$HOME/models/echobridge/qwen3asr-0.6b-text-q8_0.gguf"
                     --mmproj "$HOME/models/echobridge/qwen3asr-0.6b-mmproj-q8_0.gguf")
            "$PY" scripts/vad_parity.py prep --out "$d"
            "$PY" scripts/vad_parity.py fixtures-dump --tool "$TOOL" --out "$d"
            "$PY" scripts/vad_parity.py fixtures-dump --tool "$TOOL" --out "$d" --playback
            echo "nvidia-smi before: $(smi)"
            flock "$LOCK" bash -c '
                bench=$1; shift; d=$1; shift
                for sub in fixtures fixtures_pb; do
                    D=$d/$sub
                    "$bench" "$@" --manifest $D/manifest_all.jsonl --hyp-out $D/hyp_fast.jsonl --path fast > $D/asr_fast.log 2>&1
                    "$bench" "$@" --manifest $D/manifest_all.jsonl --hyp-out $D/hyp_seq.jsonl --path seq > $D/asr_seq.log 2>&1
                    "$bench" "$@" --manifest $D/manifest_hotword.jsonl --hyp-out $D/hyp_hotword_fast.jsonl --path fast \
                        --hotwords "溟月|小鲸鱼" > $D/asr_hotword_fast.log 2>&1
                    "$bench" "$@" --manifest $D/manifest_hotword.jsonl --hyp-out $D/hyp_hotword_seq.jsonl --path seq \
                        --hotwords "溟月|小鲸鱼" > $D/asr_hotword_seq.log 2>&1
                    echo "$sub: asr-bench done"
                done' _ "$BUILD/echobridge-asr-bench" "$d" "${M[@]}"
            echo "nvidia-smi after: $(smi)"
            "$PY" scripts/vad_parity.py fixtures-score --out "$d"
            "$PY" scripts/vad_parity.py fixtures-score --out "$d" --playback
            ;;
        *) echo "fixtures online|offline"; return 2 ;;
    esac
}

# ---- bench (plan §7.2): C runs, and the client of the P runs -------------------------------------------------
IDLE_MAX_MIB=${IDLE_MAX_MIB:-1200}  # "GPU idle" = whole card at most this (desktop alone ≈ 435-570 MiB)
SETTLE_S=${BENCH_SETTLE_S:-20}      # VRAM/RSS read again this long after ready (PHASE9 §1.1 read Py at ready+20 s)
SAMPLE_S=${BENCH_SAMPLE_S:-10}      # VRAM/RSS sampler period during the bench
BENCH_MON=""; BENCH_ARGS=(); DROP_METHOD=""; LOCK_MODE=""
# Phase 4: extra bench_gateway.py arguments (bench_cpp appends --server-log), server overrides of the arm
# (KEY=VALUE, through cmd_start), the arm (A/B/C; empty for bench cpp) and the label printed by bench_cpp.
BENCH_EXTRA=(); START_OVERRIDES=(); BENCH_ARM=""; BENCH_LABEL=""

vram_mib() { "$SMI" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '\r '; }
rss_kib() { awk '/^VmRSS:/ {print $2}' "/proc/$1/status" 2>/dev/null || true; }

# drop_caches: page cache as root, the same as the Phase 0 cold start.  sudo -n when it works without a
# password, else WSL interop (wsl.exe -u root, measured to work 2026-12-19).  Sets DROP_METHOD.
drop_caches() {
    if sudo -n true 2>/dev/null; then
        DROP_METHOD="sudo -n"
        sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
    else
        DROP_METHOD="wsl.exe -u root"
        /mnt/c/Windows/System32/wsl.exe -d "${WSL_DISTRO_NAME:-Ubuntu-26.04}" -u root -e sh -c \
            'sync; echo 3 > /proc/sys/vm/drop_caches' < /dev/null
    fi
}

# bench_lock: hold $LOCK for the rest of this shell's life.  With GPU_LOCK_FD=n the caller holds it on the
# inherited fd n: that fd must point at $LOCK, and flock -n on it succeeds only on the caller's own open file
# description (a no-op there); any other holder makes it fail.  Without GPU_LOCK_FD: lock it on fd 8.
bench_lock() {
    if [ -n "${GPU_LOCK_FD:-}" ]; then
        if ! [[ "$GPU_LOCK_FD" =~ ^[0-9]+$ ]] \
            || [ "$(readlink -f "/proc/self/fd/$GPU_LOCK_FD" 2>/dev/null)" != "$(readlink -f "$LOCK")" ]; then
            echo "GPU_LOCK_FD=$GPU_LOCK_FD is not an open fd on $LOCK: refusing"; return 3
        fi
        flock -n "$GPU_LOCK_FD" || { echo "fd $GPU_LOCK_FD does not hold $LOCK (another holder has it): refusing"; return 3; }
        LOCK_MODE="outer, inherited fd $GPU_LOCK_FD"
    else
        exec 8>"$LOCK"
        flock -w 5 8 || { echo "GPU lock busy ($LOCK): not starting"; return 3; }
        LOCK_MODE="own, fd 8"
    fi
    LOCK_HELD=1
}

# bench_client OUTREL LOG [TURNS]: scripts/bench_gateway.py with its defaults except --out (and --turns when
# given) plus BENCH_EXTRA (Phase 4: --server-log, --voice-cancels, --g, --resend), from $ROOT, with the venv
# Python.  ECHOBRIDGE_TOKEN comes from the env file through load_env into the child only; every other
# ECHOBRIDGE_* variable is dropped.  C and P runs both use this.
bench_client() {
    local outrel=$1 log=$2 turns=${3:-}
    BENCH_ARGS=(scripts/bench_gateway.py --out "$outrel")
    if [ -n "$turns" ]; then BENCH_ARGS+=(--turns "$turns"); fi
    BENCH_ARGS+=("${BENCH_EXTRA[@]}")
    echo "bench client: $PY ${BENCH_ARGS[*]}  (url, turns, cancel samples: bench_gateway.py defaults)"
    set +e
    ( load_env "$ENV_FILE"
      for v in $(compgen -e); do case "$v" in ECHOBRIDGE_TOKEN) ;; ECHOBRIDGE_*) unset "$v" ;; esac; done
      [ -n "${ECHOBRIDGE_TOKEN:-}" ] || { echo "no ECHOBRIDGE_TOKEN in $ENV_FILE: refusing (no var/dev-token fallback)"; exit 97; }
      cd "$ROOT" && exec "$PY" "${BENCH_ARGS[@]}" ) 2>&1 | tee "$log"
    local rc=${PIPESTATUS[0]}
    set -e
    return "$rc"
}

# secret_counts FILE...: "file<TAB>token<TAB>llm_key" occurrence counts of the env file's gateway token and
# LLM key.  The values reach grep through a pipe (-f), never through argv; nothing but counts is printed.
secret_counts() {
    ( set +e
      load_env "$ENV_FILE"
      for f in "$@"; do
          [ -f "$f" ] || continue
          t=0; k=0
          [ -n "${ECHOBRIDGE_TOKEN:-}" ] && t=$(grep -a -o -F -f <(printf '%s\n' "$ECHOBRIDGE_TOKEN") -- "$f" | wc -l)
          [ -n "${ECHOBRIDGE_LLM_API_KEY:-}" ] && k=$(grep -a -o -F -f <(printf '%s\n' "$ECHOBRIDGE_LLM_API_KEY") -- "$f" | wc -l)
          printf '%s\t%s\t%s\n' "$f" "$t" "$k"
      done )
}

# write_meta FILE KEY=VALUE...: one JSON object.  A value is JSON when it parses (numbers, true/false, null),
# else a string; "@path" embeds that file (as JSON when it parses).
write_meta() {
    local f=$1; shift
    python3 - "$f" "$@" <<'PY'
import json, sys
out, pairs = sys.argv[1], sys.argv[2:]
meta = {}
for pair in pairs:
    key, _, val = pair.partition("=")
    if val.startswith("@"):
        try:
            text = open(val[1:], encoding="utf-8").read()
        except OSError:
            meta[key] = None
            continue
        try:
            meta[key] = json.loads(text)
        except ValueError:
            meta[key] = text
        continue
    try:
        meta[key] = json.loads(val)
    except ValueError:
        meta[key] = val
with open(out, "w", encoding="utf-8") as fh:
    json.dump(meta, fh, ensure_ascii=False, indent=2)
    fh.write("\n")
PY
}

# bench_summary JSON: "turns_ok turns_failed" of a bench_gateway.py report ("- -" when it has none)
bench_summary() {
    python3 - "$1" <<'PY' 2>/dev/null || echo "- -"
import json, sys
s = json.load(open(sys.argv[1], encoding="utf-8"))["summary"]
print(s["turns_ok"], s["turns_failed"])
PY
}

# server_pid PID: PID when it runs $SRV (setsid exec'd in place), else its child that does
server_pid() {
    local p=$1 c want; want=$(readlink -f "$SRV")
    if [ "$(readlink -f "/proc/$p/exe" 2>/dev/null)" = "$want" ]; then echo "$p"; return 0; fi
    for c in $(pgrep -P "$p" 2>/dev/null); do
        if [ "$(readlink -f "/proc/$c/exe" 2>/dev/null)" = "$want" ]; then echo "$c"; return 0; fi
    done
    echo "$p"
}

bench_cleanup() {  # EXIT trap of bench cpp: sampler off, server stopped, whatever happened
    if [ -n "$BENCH_MON" ]; then
        pkill -P "$BENCH_MON" 2>/dev/null || true; kill "$BENCH_MON" 2>/dev/null || true; BENCH_MON=""
    fi
    if [ -f "$pidfile" ] && alive "$(cat "$pidfile")"; then
        echo "bench: stopping the server on exit"; cmd_stop || true
    fi
}

cmd_bench() {
    local target=${1:-} n=${2:-}
    if [ "$target" = p4 ]; then shift; bench_p4 "$@"; return $?; fi
    case "$target" in cpp|py) ;; *) echo "usage: bench cpp N [--turns T] [--cold] | bench py N [--turns T] | bench p4 A|B|C NAME [...]"; return 2 ;; esac
    [[ "$n" =~ ^[0-9]+$ ]] || { echo "bench $target N: N must be a number"; return 2; }
    shift 2
    local turns="" cold=0
    while [ $# -gt 0 ]; do
        case "$1" in
            --turns) [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "--turns needs a number"; return 2; }; turns=$2; shift 2 ;;
            --cold) cold=1; shift ;;
            *) echo "unknown bench option: $1"; return 2 ;;
        esac
    done
    # Fixed place, relative --out: the C and P runs pass bench_gateway.py the same argument shape.
    local rel=var/bench/phase9/gw/bench_${target}_$n
    local base=$ROOT/$rel
    mkdir -p "$(dirname "$base")"
    if [ "$target" = py ]; then
        [ "$cold" = 0 ] || { echo "bench py has no --cold (py_run.sh drops the cache before it starts the units)"; return 2; }
        local rc=0
        bench_client "$rel.json" "$base.client.log" "$turns" || rc=$?
        echo "bench py $n: bench_gateway.py rc=$rc"
        return "$rc"
    fi
    BENCH_LABEL="cpp $n"
    bench_cpp "$n" "$turns" "$cold" "$rel" "$base"
}

# a_sha1: the arm-A server's sha1 from the step-0 manifest ($ARM_A_DIR/SHA1SUMS), empty when missing
a_sha1() { awk '$2 == "echobridge-server" {print $1}' "$ARM_A_DIR/SHA1SUMS" 2>/dev/null || true; }

# bench_p4 ARM NAME [--turns T] [--cold] [--voice-cancels N] [--g MS] [--resend REPORT]: one Phase 4 A/B-day
# run (phase4_plan.md §8.8) through bench_cpp, written to $P4_DIR/bench_p4_NAME.{json,client.log,server.log,
# samples.tsv,meta.json,fork_snap.start.txt,fork_snap.end.txt}.
#   A: $ARM_A_DIR/echobridge-server (1eeb786d; its sha1 must equal the SHA1SUMS entry), no override.
#   B: $BUILD/echobridge-server with ECHOBRIDGE_PREEMPT=1 (refused if it is the arm-A binary).
#   C: $BUILD/echobridge-server with ECHOBRIDGE_PREEMPT=0.
# LD_LIBRARY_PATH stays $LIBS (fork-snap) for every arm.  After the start, /readyz must match the arm:
# B has workers.preempt with ok=true, A and C have no workers.preempt; otherwise no turn is run (rc 8).
# --resend REPORT re-sends REPORT's 429-failed turns as a separate run with its own /metrics scrapes.
bench_p4() {
    local arm=${1:-} name=${2:-}
    case "$arm" in
        A|B|C) ;;
        *) echo "usage: bench p4 A|B|C NAME [--turns T] [--cold] [--voice-cancels N] [--g MS] [--resend REPORT]"; return 2 ;;
    esac
    [[ "$name" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "bench p4 $arm NAME: NAME must match [A-Za-z0-9_.-]+"; return 2; }
    shift 2
    local turns="" cold=0 vc="" g="" resend="" cancel_samples=""
    local wavs=()
    while [ $# -gt 0 ]; do
        case "$1" in
            --turns) [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "--turns needs a number"; return 2; }; turns=$2; shift 2 ;;
            --cold) cold=1; shift ;;
            --voice-cancels) [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "--voice-cancels needs a number"; return 2; }; vc=$2; shift 2 ;;
            --g) [[ "${2:-}" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "--g needs a number of ms"; return 2; }; g=$2; shift 2 ;;
            --resend) [ -f "${2:-}" ] || { echo "--resend needs an existing report"; return 2; }; resend=$2; shift 2 ;;
            --wav) [ -f "${2:-}" ] || { echo "--wav needs an existing file"; return 2; }; wavs+=("$2"); shift 2 ;;
            --cancel-samples) [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "--cancel-samples needs a number"; return 2; }; cancel_samples=$2; shift 2 ;;
            *) echo "unknown bench p4 option: $1"; return 2 ;;
        esac
    done
    local want; want=$(a_sha1)
    case "$arm" in
        A) SRV=$ARM_A_DIR/echobridge-server; START_OVERRIDES=()
           [ -x "$SRV" ] || { echo "no arm-A binary $SRV"; return 2; }
           local have; have=$(sha1sum "$SRV" | cut -c1-40)
           [ -n "$want" ] && [ "$have" = "$want" ] \
               || { echo "arm A: $SRV sha1 $have != SHA1SUMS ${want:-(missing)}: refusing"; return 2; } ;;
        B) SRV=$BUILD/echobridge-server; START_OVERRIDES=(ECHOBRIDGE_PREEMPT=1) ;;
        C) SRV=$BUILD/echobridge-server; START_OVERRIDES=(ECHOBRIDGE_PREEMPT=0) ;;
    esac
    if [ "$arm" != A ]; then
        [ -x "$SRV" ] || { echo "no server binary $SRV"; return 2; }
        [ "$(sha1sum "$SRV" | cut -c1-40)" != "$want" ] || { echo "arm $arm: $SRV is the arm-A binary: refusing"; return 2; }
    fi
    BENCH_ARM=$arm; BENCH_LABEL="p4 $arm $name"
    BENCH_EXTRA=()
    if [ -n "$vc" ]; then BENCH_EXTRA+=(--voice-cancels "$vc"); fi
    if [ -n "$g" ]; then BENCH_EXTRA+=(--g "$g"); fi
    if [ -n "$resend" ]; then BENCH_EXTRA+=(--resend "$resend"); fi
    if [ -n "$cancel_samples" ]; then BENCH_EXTRA+=(--cancel-samples "$cancel_samples"); fi
    for w in "${wavs[@]}"; do BENCH_EXTRA+=(--wav "$w"); done
    local rel=$P4_DIR/bench_p4_$name
    local base=$ROOT/$rel
    mkdir -p "$(dirname "$base")"
    bench_cpp "$name" "$turns" "$cold" "$rel" "$base"
}

# fork_snap_list FILE: "sha1  name" of every regular file in $LIBS, sorted by name
fork_snap_list() { ( cd "$LIBS" && find . -maxdepth 1 -type f -printf '%f\n' | sort | xargs sha1sum ) > "$1"; }

# fork_snap_vs_ref FILE: true when FILE's sha1 lines equal the step-0 reference list, false when they differ,
# null without a reference
fork_snap_vs_ref() {
    [ -f "$FORK_SNAP_REF" ] || { echo null; return 0; }
    if diff -q <(grep -E '^[0-9a-f]{40}  ' "$FORK_SNAP_REF" | sort -k2) <(sort -k2 "$1") > /dev/null; then
        echo true
    else
        echo false
    fi
}

# readyz_preempt FILE: "absent", or "ok=<true|false> state=<s> vram_mb=<n>" for /readyz workers.preempt
readyz_preempt() {
    python3 - "$1" <<'PY' 2>/dev/null || echo "unreadable"
import json, sys
try:
    w = json.load(open(sys.argv[1], encoding="utf-8")).get("workers", {})
except ValueError:
    print("unreadable"); raise SystemExit(0)
p = w.get("preempt")
print("absent" if p is None else f"ok={str(p.get('ok')).lower()} state={p.get('state')} vram_mb={p.get('vram_mb')}")
PY
}

# bench_cpp N TURNS COLD REL BASE: plan §7.2 C run.  Server from the env file on 18787 through cmd_start /
# cmd_stop (KEY=rest parser), bench_gateway.py through bench_client, VRAM (nvidia-smi.exe) and RSS
# (/proc/<pid>/status VmRSS) before / at ready / ready+SETTLE_S / after the run / after the stop, a
# SAMPLE_S sampler during the run, SIGINT stop.  Writes BASE.{json,client.log,server.log,samples.tsv,meta.json}.
bench_cpp() {
    local n=$1 turns=$2 cold=$3 rel=$4 base=$5
    PORT=${BENCH_PORT:-18787}
    local start_iso; start_iso=$(date -Is)
    local label=${BENCH_LABEL:-cpp $n}
    echo "== bench $label | turns ${turns:-30 (default)} | cold $cold | port $PORT | server $SRV | LD_LIBRARY_PATH $LD_LIBRARY_PATH | $start_iso"
    [ -x "$SRV" ] || { echo "no server binary $SRV"; return 2; }
    [ -f "$ENV_FILE" ] || { echo "no env file $ENV_FILE"; return 2; }
    if ss -Hltn "sport = :$PORT" | grep -q .; then echo "port $PORT is in use: refusing"; return 3; fi
    if [ -f "$pidfile" ] && alive "$(cat "$pidfile")"; then
        echo "a manual server runs (pid $(cat "$pidfile")): refusing"; return 3
    fi
    bench_lock || return $?
    echo "GPU lock: $LOCK_MODE"
    local v0; v0=$(vram_mib || true)
    [[ "$v0" =~ ^[0-9]+$ ]] || { echo "nvidia-smi.exe gave no reading: refusing"; return 3; }
    if [ "$v0" -gt "$IDLE_MAX_MIB" ]; then echo "GPU not idle: $v0 MiB > $IDLE_MAX_MIB MiB: refusing"; return 3; fi
    local sha_start; sha_start=$(sha1sum "$SRV" | cut -c1-40)
    local cached_start; cached_start=$(awk '/^Cached:/ {print $2}' /proc/meminfo)
    local cached0=null cached1=null drop_rc=null
    if [ "$cold" = 1 ]; then
        cached0=$(awk '/^Cached:/ {print $2}' /proc/meminfo)
        drop_rc=0; drop_caches || drop_rc=$?
        cached1=$(awk '/^Cached:/ {print $2}' /proc/meminfo)
        echo "drop_caches via $DROP_METHOD: rc $drop_rc, Cached $cached0 -> $cached1 kB"
        [ "$drop_rc" = 0 ] || { echo "page cache not dropped, a cold run would not count: refusing"; return 4; }
    fi
    rm -f "$base.json" "$base.client.log" "$base.server.log" "$base.samples.tsv" "$base.meta.json" \
          "$base.fork_snap.start.txt" "$base.fork_snap.end.txt"
    fork_snap_list "$base.fork_snap.start.txt"   # R14: the fork-snap libraries at the start and the end
    trap bench_cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP
    local smi_before; smi_before=$(smi)
    local start_rc=0
    rm -f "$RUN/server.log_path"
    cmd_start "${START_OVERRIDES[@]}" || start_rc=$?
    local log; log=$(cat "$RUN/server.log_path" 2>/dev/null || true)
    local spid="" smi_ready="" rss_ready="" smi_settled="" rss_settled="" smi_run="" rss_run="" bench_rc=null
    local bench_wall=null t_b0 ready_iso="" summary="- -" preempt_ready="-" arm_ok=true
    : > "$RUN/bench.readyz.json"; : > "$RUN/bench.healthz_ready.json"; : > "$RUN/bench.healthz_run.json"
    if [ "$start_rc" = 0 ]; then
        curl -s --max-time 3 "http://127.0.0.1:$PORT/readyz" > "$RUN/bench.readyz.json" || true
        preempt_ready=$(readyz_preempt "$RUN/bench.readyz.json")
        case "$BENCH_ARM" in
            B) [[ "$preempt_ready" == "ok=true "* ]] || arm_ok=false ;;
            A|C) [ "$preempt_ready" = absent ] || arm_ok=false ;;
        esac
        echo "/readyz workers.preempt: $preempt_ready${BENCH_ARM:+ (arm $BENCH_ARM)}"
        if [ "$arm_ok" != true ]; then
            echo "arm $BENCH_ARM: /readyz workers.preempt does not match the arm: no turn is run"
            start_rc=8
        fi
    fi
    if [ "$start_rc" = 0 ]; then
        ready_iso=$(date -Is)
        spid=$(server_pid "$(cat "$pidfile")")
        curl -s --max-time 3 "http://127.0.0.1:$PORT/healthz" > "$RUN/bench.healthz_ready.json" || true
        smi_ready=$(smi); rss_ready=$(rss_kib "$spid")
        echo "server pid $spid; at ready: $smi_ready, VmRSS $rss_ready kB; settling $SETTLE_S s"
        sleep "$SETTLE_S"
        smi_settled=$(smi); rss_settled=$(rss_kib "$spid")
        echo "ready+$SETTLE_S s: $smi_settled, VmRSS $rss_settled kB"
        local samples=$base.samples.tsv
        printf 'epoch_s\tt_s\tvram_used_mib\tgpu_util_pct\trss_kib\n' > "$samples"
        # the sampler closes the lock fds: a leftover sleep must not hold the GPU lock after the bench
        ( set +e; exec 8>&-; if [ -n "${GPU_LOCK_FD:-}" ]; then eval "exec ${GPU_LOCK_FD}>&-"; fi
          s0=$(date +%s.%N)
          while alive "$spid"; do
              now=$(date +%s.%N)
              q=$("$SMI" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d '\r ')
              printf '%.1f\t%.1f\t%s\t%s\t%s\n' "$now" "$(echo "$now - $s0" | bc -l)" "${q%%,*}" "${q##*,}" \
                  "$(rss_kib "$spid")" >> "$samples"
              sleep "$SAMPLE_S"
          done ) > /dev/null 2>&1 &
        BENCH_MON=$!
        t_b0=$(date +%s.%N)
        bench_rc=0
        BENCH_EXTRA+=(--server-log "$log")   # Phase 4: the live log (byte offsets at the /metrics scrapes)
        bench_client "$rel.json" "$base.client.log" "$turns" || bench_rc=$?
        bench_wall=$(echo "$(date +%s.%N) - $t_b0" | bc -l | xargs printf '%.1f')
        pkill -P "$BENCH_MON" 2>/dev/null || true; kill "$BENCH_MON" 2>/dev/null || true; BENCH_MON=""
        smi_run=$(smi); rss_run=$(rss_kib "$spid")
        curl -s --max-time 3 "http://127.0.0.1:$PORT/healthz" > "$RUN/bench.healthz_run.json" || true
        echo "after the run: $smi_run, VmRSS $rss_run kB; bench rc $bench_rc, wall $bench_wall s"
        summary=$(bench_summary "$base.json")
    else
        echo "no bench: the server did not become ready or does not match the arm (rc $start_rc)"
    fi
    cmd_stop || true
    local smi_stopped; smi_stopped=$(smi)
    trap - EXIT INT TERM HUP
    [ -f "$log" ] && cp "$log" "$base.server.log"
    local sha_end; sha_end=$(sha1sum "$SRV" | cut -c1-40)
    fork_snap_list "$base.fork_snap.end.txt"
    local fs_same=false; cmp -s "$base.fork_snap.start.txt" "$base.fork_snap.end.txt" && fs_same=true
    local fs_ref; fs_ref=$(fork_snap_vs_ref "$base.fork_snap.end.txt")
    echo "fork-snap libraries: unchanged during the run $fs_same, equal to the step-0 list $fs_ref"
    local counts; counts=$(secret_counts "$base.json" "$base.client.log" "$base.server.log" "$base.samples.tsv" "$log")
    local tok_total key_total
    tok_total=$(printf '%s\n' "$counts" | awk -F'\t' '{s += $2} END {print s + 0}')
    key_total=$(printf '%s\n' "$counts" | awk -F'\t' '{s += $3} END {print s + 0}')
    local nsamples=0; [ -f "$base.samples.tsv" ] && nsamples=$(($(wc -l < "$base.samples.tsv") - 1))
    write_meta "$base.meta.json" \
        target="$([ -n "$BENCH_ARM" ] && echo p4 || echo cpp)" arm="${BENCH_ARM:-null}" label="$label" \
        server_overrides="${START_OVERRIDES[*]}" readyz_preempt="$preempt_ready" \
        fork_snap_start="$base.fork_snap.start.txt" fork_snap_end="$base.fork_snap.end.txt" \
        fork_snap_unchanged="$fs_same" fork_snap_equals_step0="$fs_ref" fork_snap_ref="$FORK_SNAP_REF" \
        n="$n" turns_requested="${turns:-30}" turns_arg_given="$([ -n "$turns" ] && echo true || echo false)" \
        cold="$([ "$cold" = 1 ] && echo true || echo false)" start_iso="$start_iso" ready_iso="$ready_iso" \
        end_iso="$(date -Is)" binary="$SRV" binary_sha1_start="$sha_start" binary_sha1_end="$sha_end" \
        ld_library_path="$LIBS" port="$PORT" gpu_lock="$LOCK_MODE" cached_kb_at_start="$cached_start" \
        drop_caches_method="$DROP_METHOD" drop_caches_rc="$drop_rc" cached_kb_before_drop="$cached0" \
        cached_kb_after_drop="$cached1" nvidia_smi_before="$smi_before" start_rc="$start_rc" \
        ready_ms="${READY_MS:-null}" readyz=@"$RUN/bench.readyz.json" healthz_at_ready=@"$RUN/bench.healthz_ready.json" \
        server_pid="${spid:-null}" nvidia_smi_at_ready="$smi_ready" vmrss_kb_at_ready="${rss_ready:-null}" \
        settle_s="$SETTLE_S" nvidia_smi_ready_plus_settle="$smi_settled" vmrss_kb_ready_plus_settle="${rss_settled:-null}" \
        bench_cmd="$PY ${BENCH_ARGS[*]}" bench_rc="$bench_rc" bench_wall_s="$bench_wall" \
        bench_turns_ok="${summary% *}" bench_turns_failed="${summary#* }" \
        nvidia_smi_after_run="$smi_run" vmrss_kb_after_run="${rss_run:-null}" healthz_after_run=@"$RUN/bench.healthz_run.json" \
        stop_signal=SIGINT stop_ms="${STOP_MS:-null}" stop_rc="${STOP_RC:-null}" stop_sigkill="$STOP_KILL" \
        nvidia_smi_after_stop="$smi_stopped" sample_period_s="$SAMPLE_S" samples="$base.samples.tsv" \
        sample_rows="$nsamples" server_log_original="$log" server_log="$base.server.log" \
        secret_token_occurrences="$tok_total" secret_llm_key_occurrences="$key_total"
    local meta_counts; meta_counts=$(secret_counts "$base.meta.json")
    echo "secret counts (file, token, LLM key):"
    printf '%s\n' "$counts" "$meta_counts" | sed 's/^/  /'
    echo "== bench $label done: ready ${READY_MS:-?} ms, turns ok/failed $summary, bench rc $bench_rc," \
         "stop ${STOP_MS:-?} ms rc ${STOP_RC:-?}, sha1 $sha_end, meta $base.meta.json"
    [ "$sha_start" = "$sha_end" ] || { echo "the server binary changed during the run"; return 6; }
    if [ "$tok_total" != 0 ] || [ "$key_total" != 0 ] \
        || [ "$(printf '%s\n' "$meta_counts" | awk -F'\t' '{print $2 + $3}')" != 0 ]; then
        echo "a written file holds the token or the LLM key (counts above)"; return 7
    fi
    [ "$start_rc" != 8 ] || return 8
    [ "$start_rc" = 0 ] || return 5
    [ "$fs_same" = true ] || { echo "the fork-snap libraries changed during the run"; return 9; }
    return "$bench_rc"
}

# ---- Phase 4 model tools ----------------------------------------------------------------------------------

cmd_preempt_convert() {
    echo "preempt-convert: scripts/qwen3_preempt_convert.sh (CPU only; GGUFs that exist are kept)"
    bash "$ROOT/scripts/qwen3_preempt_convert.sh" "$@"
}

# preempt-eval CORPUS [OUT] [ARGS...]: gateway-tool --preempt-eval CORPUS --gguf $PREEMPT_GGUF --out OUT ARGS
# (OUT default $P4_DIR/preempt_eval.<time>.jsonl).  preempt-eval --FLAG ...: the arguments verbatim (e.g.
# --prompt-check [--gguf F], --outcome-check).  A run that loads the model on the GPU (--gguf without --cpu,
# not a --prompt-check/--outcome-check) holds $LOCK (or the caller's GPU_LOCK_FD) and reads nvidia-smi.exe.
cmd_preempt_eval() {
    [ -x "$TOOL" ] || { echo "no gateway tool $TOOL"; return 2; }
    [ $# -gt 0 ] || { echo "usage: preempt-eval CORPUS [OUT] [ARGS...] | preempt-eval --prompt-check|--outcome-check [ARGS...]"; return 2; }
    local args=()
    case "$1" in
        --*) args=("$@") ;;
        *)
            local corpus=$1 out=""; shift
            if [ $# -gt 0 ] && [[ "$1" != --* ]]; then out=$1; shift; fi
            [ -n "$out" ] || { mkdir -p "$ROOT/$P4_DIR"; out=$P4_DIR/preempt_eval.$(date +%Y%m%d-%H%M%S).jsonl; }
            args=("$corpus" --gguf "$PREEMPT_GGUF" --out "$out" "$@") ;;
    esac
    local a gguf=0 cpu=0 check=0
    for a in "${args[@]}"; do
        case "$a" in --gguf) gguf=1 ;; --cpu) cpu=1 ;; --prompt-check|--outcome-check) check=1 ;; esac
    done
    echo "preempt-eval: $TOOL --preempt-eval ${args[*]}"
    local rc=0
    if [ "$gguf" = 1 ] && [ "$cpu" = 0 ] && [ "$check" = 0 ]; then
        echo "nvidia-smi before: $(smi)"
        set +e
        if [ -n "${GPU_LOCK_FD:-}" ]; then
            bench_lock && "$TOOL" --preempt-eval "${args[@]}"
        else
            flock "$LOCK" "$TOOL" --preempt-eval "${args[@]}"
        fi
        rc=$?
        set -e
        echo "nvidia-smi after: $(smi)"
    else
        "$TOOL" --preempt-eval "${args[@]}" || rc=$?
    fi
    echo "preempt-eval rc=$rc"
    return "$rc"
}

sub=${1:-}
shift || true
case "$sub" in
    build) cmd_build "$@" ;;
    selftest) cmd_selftest "$@" ;;
    blackbox) cmd_blackbox "$@" ;;
    start) cmd_start "$@" ;;
    stop) cmd_stop "$@" ;;
    status) cmd_status "$@" ;;
    vram) cmd_vram "$@" ;;
    fixtures) cmd_fixtures "$@" ;;
    bench) cmd_bench "$@" ;;
    preempt-convert) cmd_preempt_convert "$@" ;;
    preempt-eval) cmd_preempt_eval "$@" ;;
    *) sed -n '2,20p' "$0"; exit 2 ;;
esac
