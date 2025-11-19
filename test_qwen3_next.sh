#!/usr/bin/env bash
set -euo pipefail

BASE_URL=${BASE_URL:-http://127.0.0.1:30000}
PROMPT=${1:-"You are a helpful assistant. Answer briefly: What is 2+3?"}

resp=$(curl -sS -X POST "${BASE_URL}/generate" \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"${PROMPT}\", \"max_new_tokens\": 32}")

echo "Response:"
echo "$resp"

/home/catid/qwen3-next-80b/.venv/bin/python - <<'PY' "$resp"
import json, sys
payload = json.loads(sys.argv[1])
text = payload.get("text")
if not text:
    raise SystemExit("No 'text' field in response; server likely not healthy.")
print("\nParsed text sample:\n", text[:200])
PY

echo "✅ Test request succeeded."
