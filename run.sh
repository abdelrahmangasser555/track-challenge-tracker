#!/usr/bin/env bash
# One-shot setup + Streamlit dashboard (macOS / Linux)
set -euo pipefail
cd "$(dirname "$0")"

python_cmd=""
for candidate in python3 python; do
  if command -v "$candidate" >/dev/null 2>&1; then
    python_cmd="$candidate"
    break
  fi
done

if [[ -z "$python_cmd" ]]; then
  echo "Python 3.10+ not found. Install Python and try again."
  exit 1
fi

exec "$python_cmd" run_dashboard.py "$@"