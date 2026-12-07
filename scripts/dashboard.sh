#!/usr/bin/env bash
# Start the portstudy dashboard inside WSL against the dry-run book.
# Usage: bash scripts/dashboard.sh [port] [data-dir ...]
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${1:-8000}"
shift || true
DIRS=("$@")
if [ ${#DIRS[@]} -eq 0 ]; then
  DIRS=("$PWD/data_dryrun")
fi
ARGS=()
for d in "${DIRS[@]}"; do ARGS+=(--data-dir "$d"); done
exec .venv/bin/python scripts/dashboard.py --port "$PORT" "${ARGS[@]}"
