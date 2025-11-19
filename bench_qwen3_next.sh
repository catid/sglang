#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BASE_URL=${BASE_URL:-http://127.0.0.1:30000}
ROUNDS=${ROUNDS:-10}
WARMUP=${WARMUP:-2}
MAX_NEW=${MAX_NEW:-64}
PROMPT=${PROMPT:-"You are a helpful assistant. Answer briefly: name three prime numbers larger than 90."}

BASE_URL=$BASE_URL ROUNDS=$ROUNDS WARMUP=$WARMUP MAX_NEW=$MAX_NEW PROMPT="$PROMPT" \
  "$ROOT/.venv/bin/python" "$ROOT/bench_qwen3_next.py"
