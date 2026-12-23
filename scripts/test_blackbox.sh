#!/usr/bin/env bash
# Protocol-level black-box suite (WebSocket + HTTP + fake LLM only).
#
#   bash scripts/test_blackbox.sh                 # whole suite (C++ echobridge-server)
#   bash scripts/test_blackbox.sh --quick         # without the tests that are slow or restart the gateway
#   bash scripts/test_blackbox.sh -q -rA          # pytest options only: whole suite
#   bash scripts/test_blackbox.sh tests/blackbox/test_preempt.py -v
#   ECHOBRIDGE_BB_CMD=/path/to/echobridge-server bash scripts/test_blackbox.sh
#
# Runs on Linux/WSL and in Git Bash on Windows.  Stop the deployed server first: the tests need the GPU to
# themselves (two workers take about 5.8 GB of the card, ECHOBRIDGE_BB_WORKERS=1 about 6 GB).
#
# Env: ECHOBRIDGE_BB_CMD (default ~/build/echobridge/echobridge-server; Windows build\win\echobridge-server.exe),
#      ECHOBRIDGE_BB_ENV_FILE (default ~/.config/echobridge/echobridge.env; Windows E:\EchoBridge\config\...),
#      ECHOBRIDGE_BB_WORKERS (default 2 with pytest-xdist installed, else 1),
#      ECHOBRIDGE_BB_AUDIO_DIR (default var/), ECHOBRIDGE_BB_READY_TIMEOUT_S.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "$(uname -s)" in
    MINGW*|MSYS*)
        PYTHON="${ECHOBRIDGE_PYTHON:-$ROOT/build/tools/eb-py/Scripts/python.exe}"
        export ECHOBRIDGE_BB_CMD="${ECHOBRIDGE_BB_CMD:-$(cygpath -w "$ROOT/build/win/echobridge-server.exe")}"
        export ECHOBRIDGE_BB_ENV_FILE="${ECHOBRIDGE_BB_ENV_FILE:-E:\\EchoBridge\\config\\echobridge.env}"
        export PYTHONUTF8=1
        ;;
    *)
        PYTHON="${ECHOBRIDGE_PYTHON:-$HOME/.venvs/echobridge/bin/python}"
        export ECHOBRIDGE_BB_CMD="${ECHOBRIDGE_BB_CMD:-$HOME/build/echobridge/echobridge-server}"
        ;;
esac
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

WORKERS="${ECHOBRIDGE_BB_WORKERS:-2}"
if [ "$WORKERS" -gt 2 ]; then
    echo "ECHOBRIDGE_BB_WORKERS: at most 2 gateways fit on the GPU" >&2
    exit 2
fi
if [ "$WORKERS" -eq 2 ]; then
    if "$PYTHON" -c "import xdist" 2>/dev/null; then
        set -- -n 2 --dist loadgroup --no-loadscope-reorder "$@"
    else
        echo "pytest-xdist is not installed: running one worker" >&2
    fi
fi

ECHOBRIDGE_BLACKBOX=1 PYTHONPATH=. "$PYTHON" -m pytest -p no:cacheprovider "$@"
