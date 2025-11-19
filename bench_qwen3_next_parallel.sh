#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BASE_URL=${BASE_URL:-http://127.0.0.1:30000}
MAX_CONC=${MAX_CONC:-128}   # set 1024 to sweep higher
MAX_NEW=${MAX_NEW:-256}
REQUESTS_PER_LEVEL=${REQUESTS_PER_LEVEL:-4}
PROMPT=${PROMPT:-"You are a helpful assistant. Write three concise bullet points about renewable energy trends in 2025."}

BASE_URL=$BASE_URL MAX_CONC=$MAX_CONC MAX_NEW=$MAX_NEW REQUESTS_PER_LEVEL=$REQUESTS_PER_LEVEL PROMPT="$PROMPT" \
  "$ROOT/.venv/bin/python" "$ROOT/bench_qwen3_next_parallel.py"
