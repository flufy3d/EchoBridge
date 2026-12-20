#!/usr/bin/env bash
# Protocol-level black-box suite (WebSocket + HTTP + fake LLM only).
#
#   bash scripts/test_blackbox.sh                 # whole suite, Python gateway
#   bash scripts/test_blackbox.sh -q -rA          # pytest options only: whole suite
#   bash scripts/test_blackbox.sh tests/blackbox/test_http.py -q -x   # one file
#   ECHOBRIDGE_BB_CMD=/path/to/echobridge-server bash scripts/test_blackbox.sh
#
# tests/blackbox is collected only when no test path is given, so a file or
# node id selects just that.  The script adds no verbosity flag of its own
# (pytest -qq would hide the "N passed" line).
#
# Env: ECHOBRIDGE_BB_ENV_FILE (default ~/.config/echobridge/echobridge.env),
#      ECHOBRIDGE_BB_AUDIO_DIR (default var/), ECHOBRIDGE_BB_READY_TIMEOUT_S.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${ECHOBRIDGE_PYTHON:-$HOME/.venvs/echobridge/bin/python}"
cd "$ROOT"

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
