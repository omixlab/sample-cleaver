#!/usr/bin/env bash
# ==============================================================================
# Cleaver Web Interface Launcher
# Starts the Flask web application on localhost:5000 (or custom port).
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-5000}"

if [[ -n "${PYTHON_CMD:-}" ]]; then
    :
elif [[ -x "/home/omixlab/miniconda3/envs/botrytis/bin/python" ]]; then
    PYTHON_CMD="/home/omixlab/miniconda3/envs/botrytis/bin/python"
elif command -v python3 &>/dev/null; then
    PYTHON_CMD="$(command -v python3)"
else
    PYTHON_CMD="python"
fi

echo "=========================================================================="
echo "Starting Cleaver Web Application"
echo "Host: http://${HOST}:${PORT}"
echo "Python: $(${PYTHON_CMD} --version 2>&1)"
echo "=========================================================================="

exec "${PYTHON_CMD}" "${ROOT_DIR}/web.py" --host "${HOST}" --port "${PORT}"
