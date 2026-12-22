#!/usr/bin/env bash
# Protocol-level black-box suite (WebSocket + HTTP + fake LLM only).
#
#   bash scripts/test_blackbox.sh                 # whole suite (C++ echobridge-server)
#   bash scripts/test_blackbox.sh --quick         # without the tests that are slow or restart the gateway
#   bash scripts/test_blackbox.sh -q -rA          # pytest options only: whole suite
#   bash scripts/test_blackbox.sh tests/blackbox/test_preempt.py -v
#   ECHOBRIDGE_BB_CMD=/path/to/echobridge-server bash scripts/test_blackbox.sh
#
# Env: ECHOBRIDGE_BB_CMD (default ~/build/echobridge/echobridge-server),
#      ECHOBRIDGE_BB_ENV_FILE (default ~/.config/echobridge/echobridge.env),
#      ECHOBRIDGE_BB_AUDIO_DIR (default var/), ECHOBRIDGE_BB_READY_TIMEOUT_S.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${ECHOBRIDGE_PYTHON:-$HOME/.venvs/echobridge/bin/python}"
export ECHOBRIDGE_BB_CMD="${ECHOBRIDGE_BB_CMD:-$HOME/build/echobridge/echobridge-server}"
cd "$ROOT"

if [ "${1:-}" = "--quick" ]; then
    shift
    set -- -m "not slow" "$@"
fi
has_path=0
for arg in "$@"; do
    case "$arg" in
        tests/*|./tests/*|*.py|*.py::*) has_path=1 ;;
    esac
done
if [ "$has_path" -eq 0 ]; then
    set -- tests/blackbox "$@"
fi

ECHOBRIDGE_BLACKBOX=1 PYTHONPATH=. "$PYTHON" -m pytest -p no:cacheprovider "$@"
