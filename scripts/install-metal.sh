#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
case "${1:-}" in
  -h|--help)
    echo "Usage: bash setup.sh [--update]"
    echo "Installs the Metal backend into .venv using Python 3.11+. Set PYTHON to choose the interpreter."
    exit 0 ;;
  --update) git pull --ff-only ;;
  "") ;;
  *) echo "Unexpected option: $1" >&2; exit 2 ;;
esac
if [[ "$(uname -m)" != arm64 ]]; then
  echo "Run setup from an arm64 terminal on Apple Silicon." >&2
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  python="${PYTHON:-python3}"
  "$python" -c 'import platform, sys; sys.exit(0 if platform.machine() == "arm64" and sys.version_info >= (3, 11) else "Set PYTHON to an arm64 Python 3.11+ interpreter.")'
  "$python" -m venv .venv
fi
.venv/bin/python -m pip install -e .
echo "Start chatting with $root/.venv/bin/qwengine-cli --chat"
