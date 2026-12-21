#!/usr/bin/env bash
# Single-process health watchdog for EchoBridge (C++ engine).
#
# Runs from echobridge-watchdog.timer every 30 s.  Restarts echobridge-gateway
# after THRESHOLD consecutive /healthz or post-grace /readyz failures.
set -uo pipefail

MODE="${ECHOBRIDGE_WATCHDOG_MODE:-user}"
GATEWAY_URL="${ECHOBRIDGE_GATEWAY_URL:-http://127.0.0.1:${ECHOBRIDGE_PORT:-18787}}"
THRESHOLD="${ECHOBRIDGE_WATCHDOG_FAILURES:-2}"
GRACE_S="${ECHOBRIDGE_WATCHDOG_GRACE_S:-90}"

if [[ "$MODE" == "system" ]]; then
  SYSTEMCTL=(systemctl)
  STATE_DIR="/run/echobridge-watchdog"
else
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
  SYSTEMCTL=(systemctl --user)
  STATE_DIR="${XDG_RUNTIME_DIR}/echobridge-watchdog"
fi

if ! mkdir -p "$STATE_DIR" 2>/dev/null; then
  STATE_DIR="/tmp/echobridge-watchdog-$(id -u)"
  mkdir -p "$STATE_DIR"
fi

log() {
  echo "echobridge-watchdog: $*" >&2
}

unit_state() {
  "${SYSTEMCTL[@]}" is-active "$1" 2>/dev/null || true
}

unit_age_s() {
  local unit="$1" start now
  start="$("${SYSTEMCTL[@]}" show "$unit" -p ActiveEnterTimestampMonotonic --value 2>/dev/null || true)"
  if [[ ! "$start" =~ ^[0-9]+$ ]] || ((start == 0)); then
    echo 999999
    return
  fi
  now="$(awk '{printf "%.0f", $1 * 1000000}' /proc/uptime)"
  echo $(((now - start) / 1000000))
}

count_file() {
  echo "$STATE_DIR/$1.failures"
}

record_failure() {
  local unit="$1" file count
  file="$(count_file "$unit")"
  count=0
  [[ -f "$file" ]] && count="$(cat "$file" 2>/dev/null || echo 0)"
  count=$((count + 1))
  echo "$count" >"$file"
  echo "$count"
}

clear_failure() {
  rm -f "$(count_file "$1")"
}

unit="echobridge-gateway"
state="$(unit_state "$unit")"
if [[ "$state" == "activating" || "$state" == "reloading" ]]; then
  exit 0
fi

age="$(unit_age_s "$unit")"
healthy=0
if [[ "$state" != "active" ]]; then
  log "$unit is $state"
  healthy=1
elif ! curl -fsS --max-time 3 "${GATEWAY_URL%/}/healthz" >/dev/null 2>&1; then
  log "$unit /healthz failed"
  healthy=1
elif ((age >= GRACE_S)) && ! curl -fsS --max-time 3 "${GATEWAY_URL%/}/readyz" >/dev/null 2>&1; then
  log "$unit /readyz failed after ${age}s"
  healthy=1
fi

if ((healthy == 0)); then
  clear_failure "$unit"
  exit 0
fi

count="$(record_failure "$unit")"
log "health check failed ($count/$THRESHOLD)"
if ((count >= THRESHOLD)); then
  log "restarting $unit after repeated health failures"
  "${SYSTEMCTL[@]}" restart "$unit" || log "restart failed for $unit"
  clear_failure "$unit"
fi
