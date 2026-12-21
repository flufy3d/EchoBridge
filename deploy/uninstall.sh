#!/usr/bin/env bash
# Remove EchoBridge systemd units.  Configuration and models are kept unless --purge-env.
set -euo pipefail

MODE=""
PURGE_ENV=0
while (($#)); do
  case "$1" in
    --user) MODE=user ;;
    --system) MODE=system ;;
    --purge-env) PURGE_ENV=1 ;;
    -h|--help)
      echo "Usage: deploy/uninstall.sh [--user|--system] [--purge-env]"
      exit 0
      ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

if [[ -z "$MODE" ]]; then
  if [[ -n "${WSL_DISTRO_NAME:-}" ]]; then MODE=user; else MODE=system; fi
fi
if [[ "$MODE" == "system" && "$(id -u)" -ne 0 ]]; then
  echo "run with sudo: sudo bash deploy/uninstall.sh --system" >&2
  exit 1
fi

if [[ "$MODE" == "system" ]]; then
  UNIT_DIR=/etc/systemd/system
  ENV_DIR=/etc/echobridge
  SYSTEMCTL=(systemctl)
else
  UNIT_DIR="$HOME/.config/systemd/user"
  ENV_DIR="$HOME/.config/echobridge"
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
  SYSTEMCTL=(systemctl --user)
fi

for u in echobridge-watchdog.timer echobridge-asr-probe.timer echobridge-gateway.service echobridge-asr.service echobridge-asr-vllm.service echobridge-tts.service echobridge-asr-probe.service; do
  "${SYSTEMCTL[@]}" disable --now "$u" 2>/dev/null || true
  rm -rf "$UNIT_DIR/$u" "$UNIT_DIR/$u.d"
done
rm -f "$UNIT_DIR/echobridge-watchdog.service"
"${SYSTEMCTL[@]}" daemon-reload

if ((PURGE_ENV)); then
  rm -rf "$ENV_DIR"
  echo "removed $ENV_DIR"
else
  echo "kept $ENV_DIR (use --purge-env to remove)"
fi

echo "EchoBridge units removed."
