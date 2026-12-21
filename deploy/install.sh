#!/usr/bin/env bash
# Install EchoBridge (single-process C++ engine) as a systemd service.
#
#   WSL2 / user:    bash deploy/install.sh --user
#   native Linux:   sudo bash deploy/install.sh --system
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE=""
START=1
ENV_SRC=""
PORT="${ECHOBRIDGE_PORT:-18787}"
BIN="${ECHOBRIDGE_BIN:-}"

usage() {
  cat <<'EOF'
Usage: deploy/install.sh [--user|--system] [options]

  --user              install per-user units (no sudo)
  --system            install system units (requires root)
  --no-start          install and enable units but do not start them
  --env-file PATH     copy an existing env file instead of creating one
  --bin PATH          path to echobridge-server binary (default ~/build/echobridge/echobridge-server)
  --port PORT         gateway port (default 18787)
EOF
}

while (($#)); do
  case "$1" in
    --user) MODE=user ;;
    --system) MODE=system ;;
    --no-start) START=0 ;;
    --env-file) ENV_SRC="${2:?--env-file needs a path}"; shift ;;
    --bin) BIN="${2:?--bin needs a path}"; shift ;;
    --port) PORT="${2:?--port needs a number}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if [[ -z "$MODE" ]]; then
  if [[ -n "${WSL_DISTRO_NAME:-}" ]]; then MODE=user; else MODE=system; fi
fi
if [[ "$MODE" == "system" && "$(id -u)" -ne 0 ]]; then
  echo "system install requires root; run: sudo bash deploy/install.sh --system" >&2
  exit 1
fi

if [[ "$MODE" == "system" ]]; then
  SERVICE_USER="${SUDO_USER:-root}"
  SERVICE_HOME="$(getent passwd "$SERVICE_USER" | cut -d: -f6)"
  UNIT_DIR=/etc/systemd/system
  ENV_DIR=/etc/echobridge
  WANTED_BY=multi-user.target
  MODE_NAME=system
  SYSTEMCTL=(systemctl)
else
  SERVICE_USER="$(id -un)"
  SERVICE_HOME="$HOME"
  UNIT_DIR="$HOME/.config/systemd/user"
  ENV_DIR="$HOME/.config/echobridge"
  WANTED_BY=default.target
  MODE_NAME=user
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
  SYSTEMCTL=(systemctl --user)
fi
ENV_FILE="$ENV_DIR/echobridge.env"
BIN="${BIN:-$SERVICE_HOME/build/echobridge/echobridge-server}"

if [[ ! -x "$BIN" ]]; then
  echo "echobridge-server binary not found or not executable: $BIN" >&2
  echo "build it first (see docs/DEPLOY.md) or pass --bin PATH" >&2
  exit 1
fi

mkdir -p "$UNIT_DIR" "$ENV_DIR"
chmod 700 "$ENV_DIR"

if [[ -n "$ENV_SRC" ]]; then
  install -m 600 "$ENV_SRC" "$ENV_FILE"
fi
if [[ ! -s "$ENV_FILE" ]]; then
  install -m 600 "$ROOT/config/echobridge.example.env" "$ENV_FILE"
  sed -i \
    -e "s|^ECHOBRIDGE_BIND=.*|ECHOBRIDGE_BIND=127.0.0.1|" \
    -e "s|^ECHOBRIDGE_PORT=.*|ECHOBRIDGE_PORT=$PORT|" \
    -e "s|^ECHOBRIDGE_DEV=.*|ECHOBRIDGE_DEV=0|" \
    "$ENV_FILE"
  chmod 600 "$ENV_FILE"
fi
if [[ "$MODE" == "system" ]]; then
  chown "$SERVICE_USER":"$SERVICE_USER" "$ENV_FILE"
fi

render() {
  local src="$1" dst="$2"
  sed \
    -e "s|@ROOT@|$ROOT|g" \
    -e "s|@HOME@|$SERVICE_HOME|g" \
    -e "s|@USER@|$SERVICE_USER|g" \
    -e "s|@ENV_FILE@|$ENV_FILE|g" \
    -e "s|@BIN@|$BIN|g" \
    -e "s|@WANTED_BY@|$WANTED_BY|g" \
    -e "s|@MODE@|$MODE_NAME|g" \
    "$src" >"$dst"
  if [[ "$MODE" == "user" ]]; then
    sed -i '/^User=/d' "$dst"
  fi
}

render "$ROOT/deploy/systemd/echobridge-gateway.service.in" "$UNIT_DIR/echobridge-gateway.service"
render "$ROOT/deploy/systemd/echobridge-watchdog.service.in" "$UNIT_DIR/echobridge-watchdog.service"
install -m 644 "$ROOT/deploy/systemd/echobridge-watchdog.timer" "$UNIT_DIR/echobridge-watchdog.timer"
if [[ "$MODE" == "system" ]]; then
  sed -i 's|^User=.*|User=root|' "$UNIT_DIR/echobridge-watchdog.service"
fi

# Clean up any leftover legacy worker units from pre-Phase-9 installs.
for legacy in echobridge-asr.service echobridge-asr-vllm.service echobridge-tts.service echobridge-asr-probe.timer echobridge-asr-probe.service; do
  "${SYSTEMCTL[@]}" disable --now "$legacy" >/dev/null 2>&1 || true
  rm -rf "$UNIT_DIR/$legacy" "$UNIT_DIR/$legacy.d"
done

"${SYSTEMCTL[@]}" daemon-reload
"${SYSTEMCTL[@]}" enable echobridge-gateway.service echobridge-watchdog.timer >/dev/null

if ((START)); then
  "${SYSTEMCTL[@]}" restart echobridge-gateway.service
  "${SYSTEMCTL[@]}" restart echobridge-watchdog.timer
fi

echo
echo "EchoBridge installed ($MODE_NAME mode, single-process C++ engine)"
echo "  binary:  $BIN"
echo "  units:   $UNIT_DIR"
echo "  env:     $ENV_FILE (mode 600, not printed)"
echo "  gateway: http://127.0.0.1:$PORT"
echo "  status:  bash deploy/status.sh --$MODE_NAME"
