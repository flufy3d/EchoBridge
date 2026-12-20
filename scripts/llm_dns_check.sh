#!/usr/bin/env bash
# llm_dns_check.sh [OUTDIR]: the LLM client against a resolver that never answers (review-fix step, findings R3
# and R6).  CPU only, no GPU, no server: echobridge-gateway-tool --llm-check runs LlmClient/LlmStream as the
# gateway does, and llm_main calls llm_process_init() as server.cpp main() does.
#
# Inside `unshare -rm` (an unprivileged user + mount namespace) /etc/resolv.conf is bind-mounted to a file
# naming 192.0.2.1 (TEST-NET-1, never answers), so every getaddrinfo times out.  Each case runs twice:
#   ours      the process's own resolver options (llm_process_init: RES_OPTIONS=timeout:1 attempts:3)
#   glibc     RES_OPTIONS="timeout:5 attempts:2" in the environment (glibc's default; an explicit value wins
#             over llm_process_init, so this is the behaviour before the fix)
# Cases: getent ahosts (the lookup alone), --llm-check chat (3 attempts + 1 s + 2 s backoff), --llm-check abort
# at 500 ms with close (the stream thread holds the request mutex until its lookup returns: the tool's wall time),
# --llm-check warm.  R6: the chat's failure line must say "no socket" (it said "reused socket" before).
#
# Pass criteria (ours): lookup <= 3.5 s; the chat stream fails in <= 13 s (its own "failed in N ms"); the abort
# tool's wall time <= 4 s; warm <= 4 s; the tool logged RES_OPTIONS=timeout:1 attempts:3; "no socket".
set -u
ROOT=/mnt/e/Projects/EchoBridge
OUT=${1:-$ROOT/var/bench/phase9/p3_int/review-fix/dns}
T=$HOME/build/echobridge/echobridge-gateway-tool
mkdir -p "$OUT"
RESOLV=$OUT/resolv.blackhole
echo "nameserver 192.0.2.1" > "$RESOLV"
cat > "$OUT/inner.sh" <<'EOS'
set -u
RESOLV=$1; T=$2; MODE=$3
mount --bind "$RESOLV" /etc/resolv.conf || { echo "mount failed"; exit 3; }
export LD_LIBRARY_PATH=$HOME/build/fork-snap/bin
if [ "$MODE" = glibc ]; then export RES_OPTIONS="timeout:5 attempts:2"; else unset RES_OPTIONS; fi
ORIGIN="--origin https://llm.example.com --path /v1/chat/completions --models-path /v1/models --no-key"
now() { date +%s.%N; }
$T --help > /dev/null 2>&1  # load the libraries once, so no wall time below includes a cold load
# getent does not call llm_process_init: give it the value the tool runs with (logged by chat below)
if [ "$MODE" = glibc ]; then G="$RES_OPTIONS"; else G="timeout:1 attempts:3"; fi
t0=$(now); RES_OPTIONS="$G" getent ahosts llm.example.com >/dev/null 2>&1; rc=$?
echo "getent_rc=$rc getent_s=$(echo "$(now) - $t0" | bc -l) (RES_OPTIONS=$G)"
t0=$(now); $T --llm-check chat $ORIGIN --total 30 --ft 8 --log-level DEBUG > chat.log 2>&1
echo "chat_rc=$? chat_wall_s=$(echo "$(now) - $t0" | bc -l)"
grep -h "llm stream failed\|resolver RES_OPTIONS" chat.log | sed 's/^/  chat: /'
t0=$(now); $T --llm-check abort --abort-after-ms 500 --abort-close $ORIGIN > abort.log 2>&1
echo "abort_rc=$? abort_wall_s=$(echo "$(now) - $t0" | bc -l)"
grep -ho "aborted in [0-9]* ms" abort.log | head -1 | sed 's/^/  abort: /'
grep -h "llm stream aborted" abort.log | sed 's/^/  abort: /'
t0=$(now); $T --llm-check warm $ORIGIN --prewarm 1 > warm.log 2>&1
echo "warm_rc=$? warm_wall_s=$(echo "$(now) - $t0" | bc -l)"
EOS
for MODE in ours glibc; do
  mkdir -p "$OUT/$MODE"
  ( cd "$OUT/$MODE" && unshare -rm bash "$OUT/inner.sh" "$RESOLV" "$T" "$MODE" ) > "$OUT/$MODE.out" 2>&1
  echo "== $MODE"; cat "$OUT/$MODE.out"
done
v() { grep -o "$2=[0-9.]*" "$OUT/$1.out" | head -1 | cut -d= -f2; }
ms() { grep -o "llm stream $2 in [0-9]* ms" "$OUT/$1.out" | head -1 | grep -o "[0-9]* ms" | cut -d" " -f1; }
python3 - "$OUT" "$(v ours getent_s)" "$(ms ours failed)" "$(v ours abort_wall_s)" "$(v ours warm_wall_s)" \
         "$(grep -c 'no socket' "$OUT/ours.out")" "$(grep -c 'resolver RES_OPTIONS=timeout:1 attempts:3' "$OUT/ours.out")" \
         "$(v glibc getent_s)" "$(ms glibc failed)" "$(v glibc abort_wall_s)" "$(v glibc warm_wall_s)" <<'EOP'
import json, sys
out = sys.argv[1]
getent, chat_ms, abort, warm = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
nosock, opt = int(sys.argv[6]), int(sys.argv[7])
glibc = dict(zip(["getent_s", "chat_failed_ms", "abort_wall_s", "warm_wall_s"], map(float, sys.argv[8:12])))
crit = {"getent_s<=3.5": getent <= 3.5, "chat_failed_ms<=13000": chat_ms <= 13000, "abort_wall_s<=4": abort <= 4,
        "warm_wall_s<=4": warm <= 4, "chat failure says 'no socket'": nosock >= 1,
        "tool runs with RES_OPTIONS=timeout:1 attempts:3": opt >= 1}
res = {"llm_dns_check": "pass" if all(crit.values()) else "FAIL", "criteria": crit,
       "ours": {"getent_s": getent, "chat_failed_ms": chat_ms, "abort_wall_s": abort, "warm_wall_s": warm},
       "glibc_default": glibc}
open(out + "/summary.json", "w").write(json.dumps(res, indent=1))
print(json.dumps(res))
sys.exit(0 if all(crit.values()) else 1)
EOP
